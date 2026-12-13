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

#include <baremetal/baremetal.h>

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: " fmt "\n", __FILE__, __LINE__,       \
                    ##__VA_ARGS__);                                            \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

#define CHECK_STATUS(st, expected, msg)                                        \
    CHECK((st) == (expected), "%s: got %d (%s), expected %d (%s)", (msg),      \
          (int)(st), bm_status_str(st), (int)(expected),                       \
          bm_status_str(expected))

// ---------------------------------------------------------------------------
// Deterministic PRNG & FP16 / W4A16 Helpers
// ---------------------------------------------------------------------------

typedef struct rng_state {
    uint64_t s;
} rng_state;

static uint64_t rng_next(rng_state *r)
{
    uint64_t x = r->s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    r->s = x;
    return x;
}

static float rng_f32(rng_state *r, float lo, float hi)
{
    double u = (double)(rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + u * (hi - lo));
}

static uint16_t f32_to_f16(float x)
{
    _Float16 h = (_Float16)x;
    uint16_t b = 0u;
    memcpy(&b, &h, 2);
    return b;
}

static float f16_to_f32(uint16_t b)
{
    _Float16 h = 0;
    memcpy(&h, &b, 2);
    return (float)h;
}

static void fill_f16_buf(id<MTLBuffer> buf, size_t count, rng_state *r,
                         float lo, float hi)
{
    uint16_t *p = (uint16_t *)buf.contents;
    for (size_t i = 0u; i < count; i++) {
        p[i] = f32_to_f16(rng_f32(r, lo, hi));
    }
}

static void fill_w4a16(id<MTLBuffer> w_buf, id<MTLBuffer> s_buf,
                       id<MTLBuffer> z_buf, size_t rows, size_t cols,
                       uint32_t gs, int has_zeros, rng_state *r, float scale_hi)
{
    uint8_t *w = (uint8_t *)w_buf.contents;
    uint16_t *s = (uint16_t *)s_buf.contents;
    uint8_t *z = has_zeros ? (uint8_t *)z_buf.contents : NULL;
    size_t wb = rows * (cols / 2u);
    for (size_t i = 0u; i < wb; i++) {
        w[i] = (uint8_t)(rng_next(r) & 0xFFu);
    }
    size_t ng = cols / gs;
    size_t tot_g = rows * ng;
    for (size_t gi = 0u; gi < tot_g; gi++) {
        float sv = rng_f32(r, 0.25f * scale_hi, scale_hi);
        if (!has_zeros && (rng_next(r) & 1u)) {
            sv = -sv;
        }
        s[gi] = f32_to_f16(sv);
    }
    if (has_zeros) {
        size_t zb = (tot_g + 1u) / 2u;
        for (size_t i = 0u; i < zb; i++) {
            uint8_t z0 = (uint8_t)(5u + (rng_next(r) % 6u));
            uint8_t z1 = (uint8_t)(5u + (rng_next(r) % 6u));
            z[i] = (uint8_t)(z0 | (z1 << 4));
        }
    }
}

// ---------------------------------------------------------------------------
// Double-Precision CPU Reference Implementations
// ---------------------------------------------------------------------------

static void ref_dequant_w4a16_row(const uint8_t *w, const uint16_t *s,
                                  const uint8_t *z, size_t row, size_t cols,
                                  uint32_t gs, int has_zeros, double *out)
{
    size_t ng = cols / gs;
    const uint8_t *wr = w + row * (cols / 2u);
    const uint16_t *sr = s + row * ng;
    for (size_t g = 0u; g < ng; g++) {
        double sc = (double)f16_to_f32(sr[g]);
        int zp = 0;
        if (has_zeros) {
            size_t gi = row * ng + g;
            uint8_t zb = z[gi >> 1];
            zp = (gi & 1u) ? (int)((zb >> 4) & 0xFu) : (int)(zb & 0xFu);
        }
        size_t c0 = g * gs;
        for (size_t c = 0u; c < gs; c += 2u) {
            uint8_t b = wr[(c0 + c) >> 1];
            int q0 = (int)(b & 0xFu);
            int q1 = (int)((b >> 4) & 0xFu);
            out[c0 + c] = sc * (double)(q0 - zp);
            out[c0 + c + 1u] = sc * (double)(q1 - zp);
        }
    }
}

static void ref_qgemm(const double *a, const uint8_t *w, const uint16_t *s,
                      const uint8_t *z, uint32_t m, uint32_t n, uint32_t k,
                      uint32_t gs, int has_zeros, double *c_out)
{
    double *wrow = malloc((size_t)k * sizeof(double));
    for (uint32_t ni = 0u; ni < n; ni++) {
        ref_dequant_w4a16_row(w, s, z, ni, k, gs, has_zeros, wrow);
        for (uint32_t mi = 0u; mi < m; mi++) {
            double acc = 0.0;
            const double *ar = a + (size_t)mi * k;
            for (uint32_t ki = 0u; ki < k; ki++) {
                acc += ar[ki] * wrow[ki];
            }
            c_out[(size_t)mi * n + ni] = (double)f16_to_f32(f32_to_f16((float)acc));
        }
    }
    free(wrow);
}

static void ref_f16_gemm(const double *a, const uint16_t *w, uint32_t m,
                         uint32_t n, uint32_t k, double *c_out)
{
    for (uint32_t mi = 0u; mi < m; mi++) {
        const double *ar = a + (size_t)mi * k;
        for (uint32_t ni = 0u; ni < n; ni++) {
            const uint16_t *wr = w + (size_t)ni * k;
            double acc = 0.0;
            for (uint32_t ki = 0u; ki < k; ki++) {
                acc += ar[ki] * (double)f16_to_f32(wr[ki]);
            }
            c_out[(size_t)mi * n + ni] = (double)f16_to_f32(f32_to_f16((float)acc));
        }
    }
}

static void ref_rmsnorm(const double *x, const uint16_t *w, uint32_t rows,
                        uint32_t dim, float eps, double *y)
{
    for (uint32_t r = 0u; r < rows; r++) {
        const double *xr = x + (size_t)r * dim;
        double *yr = y + (size_t)r * dim;
        double ss = 0.0;
        for (uint32_t c = 0u; c < dim; c++) {
            ss += xr[c] * xr[c];
        }
        double inv = 1.0 / sqrt(ss / (double)dim + (double)eps);
        for (uint32_t c = 0u; c < dim; c++) {
            double v = xr[c] * inv * (double)f16_to_f32(w[c]);
            yr[c] = (double)f16_to_f32(f32_to_f16((float)v));
        }
    }
}

static void ref_qknorm_rope_head(const double *src, const uint16_t *nw,
                                 uint32_t pos, uint32_t d, float rope_theta,
                                 bm_rope_layout layout, int has_qk_norm,
                                 float eps, double *dst)
{
    double tmp[128];
    if (has_qk_norm) {
        double ss = 0.0;
        for (uint32_t i = 0u; i < d; i++) {
            ss += src[i] * src[i];
        }
        double inv = 1.0 / sqrt(ss / (double)d + (double)eps);
        for (uint32_t i = 0u; i < d; i++) {
            tmp[i] = src[i] * inv * (double)f16_to_f32(nw[i]);
        }
    } else {
        for (uint32_t i = 0u; i < d; i++) {
            tmp[i] = src[i];
        }
    }
    uint32_t hd = d / 2u;
    for (uint32_t j = 0u; j < hd; j++) {
        double freq = pow((double)rope_theta, -2.0 * (double)j / (double)d);
        double ang = (double)pos * freq;
        double cv = cos(ang);
        double sv = sin(ang);
        uint32_t i0 = (layout == BM_ROPE_HALF_SPLIT) ? j : (2u * j);
        uint32_t i1 = (layout == BM_ROPE_HALF_SPLIT) ? (j + hd) : (2u * j + 1u);
        double x0 = tmp[i0], x1 = tmp[i1];
        dst[i0] = (double)f16_to_f32(f32_to_f16((float)(x0 * cv - x1 * sv)));
        dst[i1] = (double)f16_to_f32(f32_to_f16((float)(x1 * cv + x0 * sv)));
    }
}

static void ref_moe_ffn(const bm_moe_w4a16_desc *md,
                        const bm_moe_w4a16_weights *mw, const double *x,
                        uint32_t num_tokens, double *out)
{
    const uint32_t H = md->hidden;
    const uint32_t Inter = md->inter;
    const uint32_t E = md->num_experts;
    const uint32_t K = md->top_k;
    const uint32_t gs = md->group_size;
    const int hz = md->has_zeros;

    const uint16_t *w_router =
        (const uint16_t *)((__bridge id<MTLBuffer>)mw->w_router).contents;
    const uint8_t *w_gate =
        (const uint8_t *)((__bridge id<MTLBuffer>)mw->w_gate).contents;
    const uint16_t *s_gate =
        (const uint16_t *)((__bridge id<MTLBuffer>)mw->s_gate).contents;
    const uint8_t *z_gate =
        hz ? (const uint8_t *)((__bridge id<MTLBuffer>)mw->z_gate).contents
           : NULL;
    const uint8_t *w_up =
        (const uint8_t *)((__bridge id<MTLBuffer>)mw->w_up).contents;
    const uint16_t *s_up =
        (const uint16_t *)((__bridge id<MTLBuffer>)mw->s_up).contents;
    const uint8_t *z_up =
        hz ? (const uint8_t *)((__bridge id<MTLBuffer>)mw->z_up).contents
           : NULL;
    const uint8_t *w_down =
        (const uint8_t *)((__bridge id<MTLBuffer>)mw->w_down).contents;
    const uint16_t *s_down =
        (const uint16_t *)((__bridge id<MTLBuffer>)mw->s_down).contents;
    const uint8_t *z_down =
        hz ? (const uint8_t *)((__bridge id<MTLBuffer>)mw->z_down).contents
           : NULL;

    const size_t gate_w_str = (size_t)Inter * (H / 2u);
    const size_t gate_s_str = (size_t)Inter * (H / gs);
    const size_t gate_z_str = hz ? (((size_t)Inter * (H / gs) + 1u) / 2u) : 0u;
    const size_t down_w_str = (size_t)H * (Inter / 2u);
    const size_t down_s_str = (size_t)H * (Inter / gs);
    const size_t down_z_str = hz ? (((size_t)H * (Inter / gs) + 1u) / 2u) : 0u;

    double *logits = malloc((size_t)E * sizeof(double));
    double *probs = malloc((size_t)E * sizeof(double));
    double *g_out = malloc((size_t)Inter * sizeof(double));
    double *u_out = malloc((size_t)Inter * sizeof(double));
    double *swiglu = malloc((size_t)Inter * sizeof(double));
    double *d_out = malloc((size_t)H * sizeof(double));
    double *acc = malloc((size_t)H * sizeof(double));

    for (uint32_t t = 0u; t < num_tokens; t++) {
        const double *xt = x + (size_t)t * H;
        for (uint32_t e = 0u; e < E; e++) {
            double s = 0.0;
            const uint16_t *wr = w_router + (size_t)e * H;
            for (uint32_t h = 0u; h < H; h++) {
                s += xt[h] * (double)f16_to_f32(wr[h]);
            }
            logits[e] = s;
        }
        uint32_t top_e[16];
        double top_w[16];
        if (md->router_mode == BM_MOE_ROUTER_SOFTMAX_TOPK) {
            double mx = logits[0];
            for (uint32_t e = 1u; e < E; e++) {
                if (logits[e] > mx) mx = logits[e];
            }
            double sm = 0.0;
            for (uint32_t e = 0u; e < E; e++) {
                probs[e] = exp(logits[e] - mx);
                sm += probs[e];
            }
            for (uint32_t e = 0u; e < E; e++) probs[e] /= sm;
            int used[256] = {0};
            for (uint32_t k = 0u; k < K; k++) {
                uint32_t best = 0u;
                double bv = -INFINITY;
                for (uint32_t e = 0u; e < E; e++) {
                    if (used[e]) continue;
                    if (probs[e] > bv) {
                        bv = probs[e];
                        best = e;
                    }
                }
                used[best] = 1;
                top_e[k] = best;
                top_w[k] = bv;
            }
            if (md->renorm) {
                double ws = 0.0;
                for (uint32_t k = 0u; k < K; k++) ws += top_w[k];
                if (ws > 0.0) {
                    for (uint32_t k = 0u; k < K; k++) top_w[k] /= ws;
                }
            }
        } else {
            int used[256] = {0};
            for (uint32_t k = 0u; k < K; k++) {
                uint32_t best = 0u;
                double bv = -INFINITY;
                for (uint32_t e = 0u; e < E; e++) {
                    if (used[e]) continue;
                    if (logits[e] > bv) {
                        bv = logits[e];
                        best = e;
                    }
                }
                used[best] = 1;
                top_e[k] = best;
                top_w[k] = bv;
            }
            double mx = top_w[0];
            for (uint32_t k = 1u; k < K; k++) {
                if (top_w[k] > mx) mx = top_w[k];
            }
            double sm = 0.0;
            for (uint32_t k = 0u; k < K; k++) {
                top_w[k] = exp(top_w[k] - mx);
                sm += top_w[k];
            }
            for (uint32_t k = 0u; k < K; k++) top_w[k] /= sm;
        }

        memset(acc, 0, (size_t)H * sizeof(double));
        for (uint32_t k = 0u; k < K; k++) {
            uint32_t e = top_e[k];
            ref_qgemm(xt, w_gate + e * gate_w_str, s_gate + e * gate_s_str,
                      hz ? (z_gate + e * gate_z_str) : NULL, 1u, Inter, H, gs, hz,
                      g_out);
            ref_qgemm(xt, w_up + e * gate_w_str, s_up + e * gate_s_str,
                      hz ? (z_up + e * gate_z_str) : NULL, 1u, Inter, H, gs, hz,
                      u_out);
            for (uint32_t i = 0u; i < Inter; i++) {
                double gv = g_out[i];
                double silu = gv / (1.0 + exp(-gv));
                swiglu[i] =
                    (double)f16_to_f32(f32_to_f16((float)(silu * u_out[i])));
            }
            ref_qgemm(swiglu, w_down + e * down_w_str, s_down + e * down_s_str,
                      hz ? (z_down + e * down_z_str) : NULL, 1u, H, Inter, gs, hz,
                      d_out);
            for (uint32_t h = 0u; h < H; h++) {
                acc[h] += top_w[k] * d_out[h];
            }
        }
        double *ot = out + (size_t)t * H;
        for (uint32_t h = 0u; h < H; h++) {
            ot[h] = (double)f16_to_f32(f32_to_f16((float)acc[h]));
        }
    }

    free(logits);
    free(probs);
    free(g_out);
    free(u_out);
    free(swiglu);
    free(d_out);
    free(acc);
}

static void ref_moe_layer_strided(const bm_moe_layer_w4a16_desc *d,
                                  const bm_moe_layer_w4a16_weights *lw,
                                  const double *x, uint32_t seq_q,
                                  uint32_t pos_offset, double *k_cache,
                                  double *v_cache, double *out)
{
    const uint32_t H = d->hidden_dim;
    const uint32_t Hq = d->heads_q;
    const uint32_t Hkv = d->heads_kv;
    const uint32_t D = d->head_dim;
    const uint32_t q_dim = Hq * D;
    const uint32_t kv_dim = Hkv * D;
    const uint32_t n_qkv = q_dim + 2u * kv_dim;
    const uint32_t seq_kv = pos_offset + seq_q;
    const uint32_t gqa = Hq / Hkv;

    const uint16_t *na_w =
        (const uint16_t *)((__bridge id<MTLBuffer>)lw->norm_attn_w).contents;
    const uint16_t *nf_w =
        (const uint16_t *)((__bridge id<MTLBuffer>)lw->norm_ffn_w).contents;
    const uint16_t *qn_w =
        d->has_qk_norm
            ? (const uint16_t *)((__bridge id<MTLBuffer>)lw->q_norm_w).contents
            : NULL;
    const uint16_t *kn_w =
        d->has_qk_norm
            ? (const uint16_t *)((__bridge id<MTLBuffer>)lw->k_norm_w).contents
            : NULL;
    const uint8_t *qkv_w =
        (const uint8_t *)((__bridge id<MTLBuffer>)lw->qkv_w).contents;
    const uint16_t *qkv_s =
        (const uint16_t *)((__bridge id<MTLBuffer>)lw->qkv_s).contents;
    const uint8_t *qkv_z =
        d->attn_has_zeros
            ? (const uint8_t *)((__bridge id<MTLBuffer>)lw->qkv_z).contents
            : NULL;
    const uint8_t *o_w =
        (const uint8_t *)((__bridge id<MTLBuffer>)lw->o_w).contents;
    const uint16_t *o_s =
        (const uint16_t *)((__bridge id<MTLBuffer>)lw->o_s).contents;
    const uint8_t *o_z =
        d->attn_has_zeros
            ? (const uint8_t *)((__bridge id<MTLBuffer>)lw->o_z).contents
            : NULL;

    double *x_norm = malloc((size_t)seq_q * H * sizeof(double));
    double *qkv = malloc((size_t)seq_q * n_qkv * sizeof(double));
    double *q_rot = malloc((size_t)Hq * seq_q * D * sizeof(double));
    double *attn_flat = malloc((size_t)seq_q * q_dim * sizeof(double));
    double *o_out = malloc((size_t)seq_q * H * sizeof(double));
    double *res_mid = malloc((size_t)seq_q * H * sizeof(double));
    double *moe_out = malloc((size_t)seq_q * H * sizeof(double));
    double *scores = malloc((size_t)seq_kv * sizeof(double));

    ref_rmsnorm(x, na_w, seq_q, H, d->eps, x_norm);
    ref_qgemm(x_norm, qkv_w, qkv_s, qkv_z, seq_q, n_qkv, H, d->attn_group_size,
              d->attn_has_zeros, qkv);

    for (uint32_t s = 0u; s < seq_q; s++) {
        uint32_t pos = pos_offset + s;
        for (uint32_t h = 0u; h < Hq; h++) {
            ref_qknorm_rope_head(qkv + (size_t)s * n_qkv + (size_t)h * D, qn_w,
                                 pos, D, d->rope_theta, d->rope_layout,
                                 d->has_qk_norm, d->eps,
                                 q_rot + ((size_t)h * seq_q + s) * D);
        }
        for (uint32_t kh = 0u; kh < Hkv; kh++) {
            ref_qknorm_rope_head(
                qkv + (size_t)s * n_qkv + (size_t)(Hq + kh) * D, kn_w, pos, D,
                d->rope_theta, d->rope_layout, d->has_qk_norm, d->eps,
                k_cache + ((size_t)kh * d->max_seq_len + pos) * D);
            double *vd = v_cache + ((size_t)kh * d->max_seq_len + pos) * D;
            const double *vs =
                qkv + (size_t)s * n_qkv + (size_t)(Hq + Hkv + kh) * D;
            memcpy(vd, vs, (size_t)D * sizeof(double));
        }
    }

    double scale = 1.0 / sqrt((double)D);
    for (uint32_t h = 0u; h < Hq; h++) {
        uint32_t kh = h / gqa;
        for (uint32_t s = 0u; s < seq_q; s++) {
            const double *qh = q_rot + ((size_t)h * seq_q + s) * D;
            uint32_t k_lim = (seq_q > 1u) ? (pos_offset + s + 1u) : seq_kv;
            double mx = -INFINITY;
            for (uint32_t kp = 0u; kp < k_lim; kp++) {
                const double *kr =
                    k_cache + ((size_t)kh * d->max_seq_len + kp) * D;
                double dot = 0.0;
                for (uint32_t di = 0u; di < D; di++) dot += qh[di] * kr[di];
                scores[kp] = dot * scale;
                if (scores[kp] > mx) mx = scores[kp];
            }
            double sm = 0.0;
            for (uint32_t kp = 0u; kp < k_lim; kp++) {
                scores[kp] = exp(scores[kp] - mx);
                sm += scores[kp];
            }
            double *ao = attn_flat + (size_t)s * q_dim + (size_t)h * D;
            for (uint32_t di = 0u; di < D; di++) {
                double acc = 0.0;
                for (uint32_t kp = 0u; kp < k_lim; kp++) {
                    const double *vr =
                        v_cache + ((size_t)kh * d->max_seq_len + kp) * D;
                    acc += (scores[kp] / sm) * vr[di];
                }
                ao[di] = (double)f16_to_f32(f32_to_f16((float)acc));
            }
        }
    }

    ref_qgemm(attn_flat, o_w, o_s, o_z, seq_q, H, q_dim, d->attn_group_size,
              d->attn_has_zeros, o_out);
    for (size_t i = 0u; i < (size_t)seq_q * H; i++) {
        res_mid[i] = (double)f16_to_f32(f32_to_f16((float)(x[i] + o_out[i])));
    }
    ref_rmsnorm(res_mid, nf_w, seq_q, H, d->eps, x_norm);
    ref_moe_ffn(&d->moe, &lw->moe, x_norm, seq_q, moe_out);
    for (size_t i = 0u; i < (size_t)seq_q * H; i++) {
        out[i] = (double)f16_to_f32(f32_to_f16((float)(res_mid[i] + moe_out[i])));
    }

    free(x_norm);
    free(qkv);
    free(q_rot);
    free(attn_flat);
    free(o_out);
    free(res_mid);
    free(moe_out);
    free(scores);
}

static void ref_moe_layer_paged(
    const bm_moe_layer_w4a16_desc *d, const bm_moe_layer_w4a16_weights *lw,
    const bm_llm_moe_w4a16_paged_kv_desc *pd, const double *x,
    const uint32_t *block_tables, const uint32_t *seq_lens,
    const uint16_t *k_dequant_f16, const uint16_t *v_dequant_f16, double *out)
{
    const uint32_t H = d->hidden_dim;
    const uint32_t Hq = d->heads_q;
    const uint32_t Hkv = d->heads_kv;
    const uint32_t D = d->head_dim;
    const uint32_t q_dim = Hq * D;
    const uint32_t kv_dim = Hkv * D;
    const uint32_t n_qkv = q_dim + 2u * kv_dim;
    const uint32_t M = pd->batch * pd->seq_q;
    const uint32_t gqa = Hq / Hkv;

    const uint16_t *na_w =
        (const uint16_t *)((__bridge id<MTLBuffer>)lw->norm_attn_w).contents;
    const uint16_t *nf_w =
        (const uint16_t *)((__bridge id<MTLBuffer>)lw->norm_ffn_w).contents;
    const uint16_t *qn_w =
        d->has_qk_norm
            ? (const uint16_t *)((__bridge id<MTLBuffer>)lw->q_norm_w).contents
            : NULL;
    const uint8_t *qkv_w =
        (const uint8_t *)((__bridge id<MTLBuffer>)lw->qkv_w).contents;
    const uint16_t *qkv_s =
        (const uint16_t *)((__bridge id<MTLBuffer>)lw->qkv_s).contents;
    const uint8_t *qkv_z =
        d->attn_has_zeros
            ? (const uint8_t *)((__bridge id<MTLBuffer>)lw->qkv_z).contents
            : NULL;
    const uint8_t *o_w =
        (const uint8_t *)((__bridge id<MTLBuffer>)lw->o_w).contents;
    const uint16_t *o_s =
        (const uint16_t *)((__bridge id<MTLBuffer>)lw->o_s).contents;
    const uint8_t *o_z =
        d->attn_has_zeros
            ? (const uint8_t *)((__bridge id<MTLBuffer>)lw->o_z).contents
            : NULL;

    double *x_norm = malloc((size_t)M * H * sizeof(double));
    double *qkv = malloc((size_t)M * n_qkv * sizeof(double));
    double *attn_flat = calloc((size_t)M * q_dim, sizeof(double));
    double *o_out = malloc((size_t)M * H * sizeof(double));
    double *res_mid = malloc((size_t)M * H * sizeof(double));
    double *moe_out = malloc((size_t)M * H * sizeof(double));
    double *scores = malloc((size_t)pd->max_seq_kv * sizeof(double));
    double q_head[128];

    ref_rmsnorm(x, na_w, M, H, d->eps, x_norm);
    ref_qgemm(x_norm, qkv_w, qkv_s, qkv_z, M, n_qkv, H, d->attn_group_size,
              d->attn_has_zeros, qkv);

    double scale = 1.0 / sqrt((double)D);
    for (uint32_t b = 0u; b < pd->batch; b++) {
        uint32_t sl = seq_lens[b];
        if (sl == 0u) {
            continue;
        }
        uint32_t start_pos = (sl >= pd->seq_q) ? (sl - pd->seq_q) : 0u;
        for (uint32_t qi = 0u; qi < pd->seq_q; qi++) {
            uint32_t m = b * pd->seq_q + qi;
            uint32_t pos = start_pos + qi;
            uint32_t k_lim = (pd->seq_q > 1u) ? (pos + 1u) : sl;
            if (k_lim > sl) k_lim = sl;
            for (uint32_t h = 0u; h < Hq; h++) {
                uint32_t kh = h / gqa;
                ref_qknorm_rope_head(qkv + (size_t)m * n_qkv + (size_t)h * D,
                                     qn_w, pos, D, d->rope_theta,
                                     d->rope_layout, d->has_qk_norm, d->eps,
                                     q_head);
                double mx = -INFINITY;
                for (uint32_t kp = 0u; kp < k_lim; kp++) {
                    uint32_t lblk = kp / pd->block_size;
                    uint32_t slot = kp - lblk * pd->block_size;
                    uint32_t pblk =
                        block_tables[(size_t)b * pd->max_blocks_per_seq + lblk];
                    size_t tok_idx =
                        ((size_t)pblk * Hkv + kh) * pd->block_size + slot;
                    const uint16_t *kr = k_dequant_f16 + tok_idx * D;
                    double dot = 0.0;
                    for (uint32_t di = 0u; di < D; di++) {
                        dot += q_head[di] * (double)f16_to_f32(kr[di]);
                    }
                    scores[kp] = dot * scale;
                    if (scores[kp] > mx) mx = scores[kp];
                }
                double sm = 0.0;
                for (uint32_t kp = 0u; kp < k_lim; kp++) {
                    scores[kp] = exp(scores[kp] - mx);
                    sm += scores[kp];
                }
                double *ao = attn_flat + (size_t)m * q_dim + (size_t)h * D;
                for (uint32_t di = 0u; di < D; di++) {
                    double acc = 0.0;
                    for (uint32_t kp = 0u; kp < k_lim; kp++) {
                        uint32_t lblk = kp / pd->block_size;
                        uint32_t slot = kp - lblk * pd->block_size;
                        uint32_t pblk =
                            block_tables[(size_t)b * pd->max_blocks_per_seq +
                                         lblk];
                        size_t tok_idx =
                            ((size_t)pblk * Hkv + kh) * pd->block_size + slot;
                        const uint16_t *vr = v_dequant_f16 + tok_idx * D;
                        acc += (scores[kp] / sm) * (double)f16_to_f32(vr[di]);
                    }
                    ao[di] = (double)f16_to_f32(f32_to_f16((float)acc));
                }
            }
        }
    }

    ref_qgemm(attn_flat, o_w, o_s, o_z, M, H, q_dim, d->attn_group_size,
              d->attn_has_zeros, o_out);
    for (size_t i = 0u; i < (size_t)M * H; i++) {
        res_mid[i] = (double)f16_to_f32(f32_to_f16((float)(x[i] + o_out[i])));
    }
    ref_rmsnorm(res_mid, nf_w, M, H, d->eps, x_norm);
    ref_moe_ffn(&d->moe, &lw->moe, x_norm, M, moe_out);
    for (size_t i = 0u; i < (size_t)M * H; i++) {
        out[i] =
            (double)f16_to_f32(f32_to_f16((float)(res_mid[i] + moe_out[i])));
    }

    free(x_norm);
    free(qkv);
    free(attn_flat);
    free(o_out);
    free(res_mid);
    free(moe_out);
    free(scores);
}

static void check_f16_arr(const uint16_t *got, const double *ref, size_t n,
                          double atol, double rtol, const char *tag)
{
    double max_abs = 0.0;
    double ref_max = 0.0;
    int bad_nan = 0;
    for (size_t i = 0u; i < n; i++) {
        float g = f16_to_f32(got[i]);
        if (!isfinite(g)) {
            bad_nan++;
            continue;
        }
        double a = fabs((double)g - ref[i]);
        if (a > max_abs) max_abs = a;
        if (fabs(ref[i]) > ref_max) ref_max = fabs(ref[i]);
    }
    double bound = atol + rtol * ref_max;
    CHECK(bad_nan == 0 && max_abs <= bound,
          "%s: nan=%d max_abs=%.6g bound=%.6g (ref_max=%.6g)", tag, bad_nan,
          max_abs, bound, ref_max);
}

static uint32_t ref_argmax_row(const double *row, uint32_t v)
{
    uint32_t best = 0u;
    double bv = row[0];
    for (uint32_t i = 1u; i < v; i++) {
        if (row[i] > bv) {
            bv = row[i];
            best = i;
        }
    }
    return best;
}

static uint32_t f16_argmax_row(const uint16_t *row, uint32_t v)
{
    uint32_t best = 0u;
    float bv = f16_to_f32(row[0]);
    for (uint32_t i = 1u; i < v; i++) {
        float x = f16_to_f32(row[i]);
        if (x > bv) {
            bv = x;
            best = i;
        }
    }
    return best;
}

// ---------------------------------------------------------------------------
// Non-HW Tests: Descriptor, Paged Descriptor, Overflow & NULL Validation
// ---------------------------------------------------------------------------

static bm_moe_layer_w4a16_desc make_qwen3_30b_layer_desc(void)
{
    bm_moe_layer_w4a16_desc d = {
        .hidden_dim = 2048u,
        .heads_q = 32u,
        .heads_kv = 4u,
        .head_dim = 128u, // q_dim = 4096 != hidden_dim = 2048
        .attn_group_size = 64u,
        .attn_has_zeros = 1,
        .has_qk_norm = 1,
        .max_seq_len = 32768u,
        .eps = 1e-6f,
        .rope_theta = 1000000.0f,
        .rope_layout = BM_ROPE_HALF_SPLIT,
        .moe =
            {
                .hidden = 2048u,
                .inter = 768u,
                .num_experts = 128u,
                .top_k = 8u,
                .group_size = 64u,
                .has_zeros = 1,
                .router_mode = BM_MOE_ROUTER_SOFTMAX_TOPK,
                .renorm = 1,
            },
    };
    return d;
}

static bm_moe_layer_w4a16_desc make_mixtral_8x7b_layer_desc(void)
{
    bm_moe_layer_w4a16_desc d = {
        .hidden_dim = 4096u,
        .heads_q = 32u,
        .heads_kv = 8u,
        .head_dim = 128u, // q_dim = 4096 == hidden_dim = 4096
        .attn_group_size = 64u,
        .attn_has_zeros = 1,
        .has_qk_norm = 0,
        .max_seq_len = 32768u,
        .eps = 1e-5f,
        .rope_theta = 1000000.0f,
        .rope_layout = BM_ROPE_HALF_SPLIT,
        .moe =
            {
                .hidden = 4096u,
                .inter = 14336u,
                .num_experts = 8u,
                .top_k = 2u,
                .group_size = 64u,
                .has_zeros = 1,
                .router_mode = BM_MOE_ROUTER_TOPK_SOFTMAX,
                .renorm = 0,
            },
    };
    return d;
}

static void run_non_hw_tests(void)
{
    // Valid Qwen3-30B-A3B and Mixtral-8x7B single-layer descriptors.
    bm_moe_layer_w4a16_desc q3 = make_qwen3_30b_layer_desc();
    bm_moe_layer_w4a16_desc mx = make_mixtral_8x7b_layer_desc();
    CHECK_STATUS(bm_moe_layer_w4a16_desc_check(&q3), BM_OK, "qwen3 layer desc");
    CHECK_STATUS(bm_moe_layer_w4a16_desc_check(&mx), BM_OK,
                 "mixtral layer desc");
    CHECK_STATUS(bm_moe_layer_w4a16_desc_check(NULL), BM_ERR_ARG, "null layer");

    // Invalid single-layer descriptor mutations.
    bm_moe_layer_w4a16_desc bad = q3;
    bad.hidden_dim = 32u;
    bad.moe.hidden = 32u;
    CHECK_STATUS(bm_moe_layer_w4a16_desc_check(&bad), BM_ERR_ARG, "small H");

    bad = q3;
    bad.moe.hidden = 1024u;
    CHECK_STATUS(bm_moe_layer_w4a16_desc_check(&bad), BM_ERR_ARG,
                 "moe.hidden != hidden_dim");

    bad = q3;
    bad.heads_q = 30u; // not divisible by heads_kv = 4
    CHECK_STATUS(bm_moe_layer_w4a16_desc_check(&bad), BM_ERR_ARG,
                 "heads_q % heads_kv != 0");

    bad = q3;
    bad.head_dim = 96u;
    CHECK_STATUS(bm_moe_layer_w4a16_desc_check(&bad), BM_ERR_ARG,
                 "invalid head_dim");

    bad = q3;
    bad.heads_q = 1u;
    bad.heads_kv = 1u;
    bad.head_dim = 64u;
    bad.attn_group_size = 128u; // q_dim = 64 not divisible by 128
    CHECK_STATUS(bm_moe_layer_w4a16_desc_check(&bad), BM_ERR_ARG,
                 "q_dim % attn_group_size != 0");

    bad = q3;
    bad.has_qk_norm = 2;
    CHECK_STATUS(bm_moe_layer_w4a16_desc_check(&bad), BM_ERR_ARG,
                 "bad has_qk_norm");

    bad = q3;
    bad.eps = -1e-6f;
    CHECK_STATUS(bm_moe_layer_w4a16_desc_check(&bad), BM_ERR_ARG, "neg eps");

    bad = q3;
    bad.eps = NAN;
    CHECK_STATUS(bm_moe_layer_w4a16_desc_check(&bad), BM_ERR_ARG, "nan eps");

    bad = q3;
    bad.rope_theta = 0.0f;
    CHECK_STATUS(bm_moe_layer_w4a16_desc_check(&bad), BM_ERR_ARG, "zero theta");

    bad = q3;
    bad.max_seq_len = 0u;
    CHECK_STATUS(bm_moe_layer_w4a16_desc_check(&bad), BM_ERR_ARG,
                 "zero max_seq_len");

    bad = q3;
    bad.max_seq_len = UINT32_MAX;
    CHECK_STATUS(bm_moe_layer_w4a16_desc_check(&bad), BM_ERR_ARG,
                 "huge max_seq_len");

    bad = q3;
    bad.heads_q = 0x04000000u; // q_dim overflows uint32
    bad.heads_kv = 1u;
    CHECK_STATUS(bm_moe_layer_w4a16_desc_check(&bad), BM_ERR_RANGE,
                 "q_dim uint32 overflow");

    // Full LLM descriptors: Qwen3-30B-A3B (48L, V=151936), Mixtral (32L, 32000)
    // plus boundary vocabs V=1, 137, 128256.
    bm_llm_moe_w4a16_desc llm_q3 = {
        .layer = q3,
        .num_layers = 48u,
        .vocab_size = 151936u,
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };
    CHECK_STATUS(bm_llm_moe_w4a16_desc_check(&llm_q3), BM_OK, "qwen3 llm desc");

    bm_llm_moe_w4a16_desc llm_mx = {
        .layer = mx,
        .num_layers = 32u,
        .vocab_size = 32000u,
        .embed_is_w4a16 = 0,
        .lm_head_has_zeros = 0,
        .lm_head_is_fp16 = 1,
    };
    CHECK_STATUS(bm_llm_moe_w4a16_desc_check(&llm_mx), BM_OK,
                 "mixtral llm desc");

    const uint32_t odd_vocabs[3] = {1u, 137u, 128256u};
    for (int i = 0; i < 3; i++) {
        bm_llm_moe_w4a16_desc dv = llm_q3;
        dv.vocab_size = odd_vocabs[i];
        CHECK_STATUS(bm_llm_moe_w4a16_desc_check(&dv), BM_OK, "boundary vocab");
    }

    CHECK_STATUS(bm_llm_moe_w4a16_desc_check(NULL), BM_ERR_ARG, "null llm");
    bm_llm_moe_w4a16_desc bl = llm_q3;
    bl.num_layers = 0u;
    CHECK_STATUS(bm_llm_moe_w4a16_desc_check(&bl), BM_ERR_ARG, "zero layers");
    bl = llm_q3;
    bl.num_layers = BM_LLM_MAX_LAYERS + 1u;
    CHECK_STATUS(bm_llm_moe_w4a16_desc_check(&bl), BM_ERR_ARG, "excess layers");
    bl = llm_q3;
    bl.vocab_size = 0u;
    CHECK_STATUS(bm_llm_moe_w4a16_desc_check(&bl), BM_ERR_ARG, "zero vocab");
    bl = llm_q3;
    bl.lm_head_is_fp16 = 1;
    bl.lm_head_has_zeros = 1;
    CHECK_STATUS(bm_llm_moe_w4a16_desc_check(&bl), BM_ERR_ARG,
                 "fp16 lm head with zeros");

    // Paged KV descriptor validation (NATIVE, I8, Q4).
    bm_llm_moe_w4a16_paged_kv_desc pd = {
        .batch = 8u,
        .seq_q = 1u,
        .max_seq_kv = 4096u,
        .block_size = 16u,
        .num_blocks = 2048u,
        .max_blocks_per_seq = 256u,
        .kv_format = BM_SDPA_KV_NATIVE,
        .kv_group_size = 0u,
        .kv_has_zeros = 0,
    };
    CHECK_STATUS(bm_llm_moe_w4a16_paged_desc_check(&llm_q3, &pd), BM_OK,
                 "paged native");
    pd.kv_format = BM_SDPA_KV_I8;
    pd.kv_group_size = 64u;
    pd.kv_has_zeros = 1;
    CHECK_STATUS(bm_llm_moe_w4a16_paged_desc_check(&llm_q3, &pd), BM_OK,
                 "paged i8");
    pd.kv_format = BM_SDPA_KV_Q4;
    pd.kv_group_size = 128u;
    pd.kv_has_zeros = 1;
    CHECK_STATUS(bm_llm_moe_w4a16_paged_desc_check(&llm_q3, &pd), BM_OK,
                 "paged q4 ng=1");

    bm_llm_moe_w4a16_paged_kv_desc bpd = pd;
    bpd.batch = 0u;
    CHECK_STATUS(bm_llm_moe_w4a16_paged_desc_check(&llm_q3, &bpd), BM_ERR_ARG,
                 "paged batch=0");
    bpd = pd;
    bpd.max_seq_kv = llm_q3.layer.max_seq_len + 1u;
    CHECK_STATUS(bm_llm_moe_w4a16_paged_desc_check(&llm_q3, &bpd), BM_ERR_ARG,
                 "paged max_seq_kv > max_seq_len");
    bpd = pd;
    bpd.block_size = 8u;
    CHECK_STATUS(bm_llm_moe_w4a16_paged_desc_check(&llm_q3, &bpd), BM_ERR_ARG,
                 "paged bad block_size");
    bpd = pd;
    bpd.kv_group_size = 48u;
    CHECK_STATUS(bm_llm_moe_w4a16_paged_desc_check(&llm_q3, &bpd), BM_ERR_ARG,
                 "paged bad kv_group_size");
    CHECK_STATUS(bm_llm_moe_w4a16_paged_desc_check(&llm_q3, NULL), BM_ERR_ARG,
                 "paged null");

    // NULL lifecycle guards.
    bm_moe_layer_w4a16 *lp = NULL;
    bm_llm_moe_w4a16 *mp = NULL;
    CHECK_STATUS(bm_moe_layer_w4a16_create(NULL, NULL, &q3, NULL, &lp, NULL, 0),
                 BM_ERR_ARG, "layer create null");
    CHECK_STATUS(bm_llm_moe_w4a16_create(NULL, NULL, &llm_q3, NULL, &mp, NULL, 0),
                 BM_ERR_ARG, "llm create null");
    bm_moe_layer_w4a16_free(NULL);
    bm_llm_moe_w4a16_free(NULL);
    CHECK_STATUS(bm_moe_layer_w4a16_run(NULL, NULL, NULL, NULL, NULL, 1u, 0u,
                                        BM_LLM_MOE_AUTO, NULL),
                 BM_ERR_ARG, "layer run null");
    CHECK_STATUS(bm_llm_moe_w4a16_forward(NULL, NULL, NULL, 1u, 0u, 0, NULL,
                                          NULL, BM_LLM_MOE_AUTO, NULL),
                 BM_ERR_ARG, "llm forward null");
    CHECK_STATUS(bm_llm_moe_w4a16_generate(NULL, NULL, NULL, 1u, 1u, NULL,
                                           BM_LLM_MOE_AUTO, NULL, NULL, NULL),
                 BM_ERR_ARG, "llm generate null");
}

// ---------------------------------------------------------------------------
// Metal Test Fixtures
// ---------------------------------------------------------------------------

typedef struct layer_fixture {
    bm_moe_layer_w4a16_desc desc;
    bm_moe_layer_w4a16_weights w;
    NSMutableArray<id<MTLBuffer>> *owned;
} layer_fixture;

static id<MTLBuffer> make_shared_buf(id<MTLDevice> dev, size_t bytes,
                                     NSMutableArray<id<MTLBuffer>> *owned)
{
    id<MTLBuffer> b =
        [dev newBufferWithLength:(bytes > 0u ? bytes : 16u)
                         options:MTLResourceStorageModeShared];
    CHECK(b != nil, "buffer allocation failed (%zu bytes)", bytes);
    if (b != nil) {
        memset(b.contents, 0, b.length);
        if (owned != nil) [owned addObject:b];
    }
    return b;
}

static void init_layer_fixture(id<MTLDevice> dev,
                               const bm_moe_layer_w4a16_desc *d, rng_state *rng,
                               layer_fixture *f)
{
    memset(&f->w, 0, sizeof f->w);
    f->desc = *d;
    f->owned = [NSMutableArray new];

    const uint32_t H = d->hidden_dim;
    const uint32_t q_dim = d->heads_q * d->head_dim;
    const uint32_t kv_dim = d->heads_kv * d->head_dim;
    const uint32_t n_qkv = q_dim + 2u * kv_dim;
    const uint32_t gs = d->attn_group_size;
    const int ahz = d->attn_has_zeros;

    id<MTLBuffer> na = make_shared_buf(dev, (size_t)H * 2u, f->owned);
    id<MTLBuffer> nf = make_shared_buf(dev, (size_t)H * 2u, f->owned);
    fill_f16_buf(na, H, rng, 0.8f, 1.2f);
    fill_f16_buf(nf, H, rng, 0.8f, 1.2f);
    f->w.norm_attn_w = (__bridge void *)na;
    f->w.norm_ffn_w = (__bridge void *)nf;

    if (d->has_qk_norm) {
        id<MTLBuffer> qn =
            make_shared_buf(dev, (size_t)d->head_dim * 2u, f->owned);
        id<MTLBuffer> kn =
            make_shared_buf(dev, (size_t)d->head_dim * 2u, f->owned);
        fill_f16_buf(qn, d->head_dim, rng, 0.8f, 1.2f);
        fill_f16_buf(kn, d->head_dim, rng, 0.8f, 1.2f);
        f->w.q_norm_w = (__bridge void *)qn;
        f->w.k_norm_w = (__bridge void *)kn;
    }

    float qkv_sc = 0.12f / sqrtf((float)H);
    id<MTLBuffer> qkv_w =
        make_shared_buf(dev, bm_qgemm_w_bytes(n_qkv, H), f->owned);
    id<MTLBuffer> qkv_s = make_shared_buf(
        dev, bm_qgemm_scales_count(n_qkv, H, gs) * 2u, f->owned);
    id<MTLBuffer> qkv_z =
        ahz ? make_shared_buf(dev, bm_qgemm_zeros_bytes(n_qkv, H, gs), f->owned)
            : nil;
    fill_w4a16(qkv_w, qkv_s, qkv_z, n_qkv, H, gs, ahz, rng, qkv_sc);
    f->w.qkv_w = (__bridge void *)qkv_w;
    f->w.qkv_s = (__bridge void *)qkv_s;
    f->w.qkv_z = (__bridge void *)qkv_z;

    float o_sc = 0.12f / sqrtf((float)q_dim);
    id<MTLBuffer> o_w =
        make_shared_buf(dev, bm_qgemm_w_bytes(H, q_dim), f->owned);
    id<MTLBuffer> o_s = make_shared_buf(
        dev, bm_qgemm_scales_count(H, q_dim, gs) * 2u, f->owned);
    id<MTLBuffer> o_z =
        ahz ? make_shared_buf(dev, bm_qgemm_zeros_bytes(H, q_dim, gs), f->owned)
            : nil;
    fill_w4a16(o_w, o_s, o_z, H, q_dim, gs, ahz, rng, o_sc);
    f->w.o_w = (__bridge void *)o_w;
    f->w.o_s = (__bridge void *)o_s;
    f->w.o_z = (__bridge void *)o_z;

    bm_moe_w4a16_plan mp;
    CHECK_STATUS(bm_moe_w4a16_plan_make(&d->moe, 1u, &mp), BM_OK,
                 "moe plan make");
    id<MTLBuffer> wr = make_shared_buf(dev, mp.router_bytes, f->owned);
    id<MTLBuffer> wg = make_shared_buf(dev, mp.gate_w_bytes, f->owned);
    id<MTLBuffer> sg = make_shared_buf(dev, mp.gate_s_bytes, f->owned);
    id<MTLBuffer> zg =
        d->moe.has_zeros ? make_shared_buf(dev, mp.gate_z_bytes, f->owned)
                         : nil;
    id<MTLBuffer> wu = make_shared_buf(dev, mp.gate_w_bytes, f->owned);
    id<MTLBuffer> su = make_shared_buf(dev, mp.gate_s_bytes, f->owned);
    id<MTLBuffer> zu =
        d->moe.has_zeros ? make_shared_buf(dev, mp.gate_z_bytes, f->owned)
                         : nil;
    id<MTLBuffer> wd = make_shared_buf(dev, mp.down_w_bytes, f->owned);
    id<MTLBuffer> sd = make_shared_buf(dev, mp.down_s_bytes, f->owned);
    id<MTLBuffer> zd =
        d->moe.has_zeros ? make_shared_buf(dev, mp.down_z_bytes, f->owned)
                         : nil;

    // Distinct well-separated router rows so argmax/top-k is stable against
    // tiny FP16 rounding differences in float32 vs double.
    fill_f16_buf(wr, (size_t)d->moe.num_experts * H, rng, -0.35f, 0.35f);
    float msc_g = 0.10f / sqrtf((float)H);
    float msc_d = 0.10f / sqrtf((float)d->moe.inter);
    const size_t gw_str = (size_t)d->moe.inter * (H / 2u);
    const size_t gs_str = (size_t)d->moe.inter * (H / d->moe.group_size);
    const size_t gz_str = d->moe.has_zeros ? ((gs_str + 1u) / 2u) : 0u;
    const size_t dw_str = (size_t)H * (d->moe.inter / 2u);
    const size_t ds_str = (size_t)H * (d->moe.inter / d->moe.group_size);
    const size_t dz_str = d->moe.has_zeros ? ((ds_str + 1u) / 2u) : 0u;

    for (uint32_t e = 0u; e < d->moe.num_experts; e++) {
        // Fill per-expert slices directly in place.
        uint8_t *wge = (uint8_t *)wg.contents + e * gw_str;
        uint16_t *sge = (uint16_t *)sg.contents + e * gs_str;
        uint8_t *zge = d->moe.has_zeros ? ((uint8_t *)zg.contents + e * gz_str)
                                        : NULL;
        uint8_t *wue = (uint8_t *)wu.contents + e * gw_str;
        uint16_t *sue = (uint16_t *)su.contents + e * gs_str;
        uint8_t *zue = d->moe.has_zeros ? ((uint8_t *)zu.contents + e * gz_str)
                                        : NULL;
        uint8_t *wde = (uint8_t *)wd.contents + e * dw_str;
        uint16_t *sde = (uint16_t *)sd.contents + e * ds_str;
        uint8_t *zde = d->moe.has_zeros ? ((uint8_t *)zd.contents + e * dz_str)
                                        : NULL;
        for (size_t i = 0u; i < gw_str; i++) {
            wge[i] = (uint8_t)(rng_next(rng) & 0xFFu);
            wue[i] = (uint8_t)(rng_next(rng) & 0xFFu);
        }
        for (size_t i = 0u; i < gs_str; i++) {
            float vg = rng_f32(rng, 0.25f * msc_g, msc_g);
            float vu = rng_f32(rng, 0.25f * msc_g, msc_g);
            if (!d->moe.has_zeros && (rng_next(rng) & 1u)) vg = -vg;
            if (!d->moe.has_zeros && (rng_next(rng) & 1u)) vu = -vu;
            sge[i] = f32_to_f16(vg);
            sue[i] = f32_to_f16(vu);
        }
        for (size_t i = 0u; i < dw_str; i++) {
            wde[i] = (uint8_t)(rng_next(rng) & 0xFFu);
        }
        for (size_t i = 0u; i < ds_str; i++) {
            float vd = rng_f32(rng, 0.25f * msc_d, msc_d);
            if (!d->moe.has_zeros && (rng_next(rng) & 1u)) vd = -vd;
            sde[i] = f32_to_f16(vd);
        }
        if (d->moe.has_zeros) {
            for (size_t i = 0u; i < gz_str; i++) {
                zge[i] = (uint8_t)((6u + (rng_next(rng) % 4u)) |
                                   ((6u + (rng_next(rng) % 4u)) << 4));
                zue[i] = (uint8_t)((6u + (rng_next(rng) % 4u)) |
                                   ((6u + (rng_next(rng) % 4u)) << 4));
            }
            for (size_t i = 0u; i < dz_str; i++) {
                zde[i] = (uint8_t)((6u + (rng_next(rng) % 4u)) |
                                   ((6u + (rng_next(rng) % 4u)) << 4));
            }
        }
    }

    f->w.moe.w_router = (__bridge void *)wr;
    f->w.moe.w_gate = (__bridge void *)wg;
    f->w.moe.s_gate = (__bridge void *)sg;
    f->w.moe.z_gate = (__bridge void *)zg;
    f->w.moe.w_up = (__bridge void *)wu;
    f->w.moe.s_up = (__bridge void *)su;
    f->w.moe.z_up = (__bridge void *)zu;
    f->w.moe.w_down = (__bridge void *)wd;
    f->w.moe.s_down = (__bridge void *)sd;
    f->w.moe.z_down = (__bridge void *)zd;
}

typedef struct llm_fixture {
    bm_llm_moe_w4a16_desc desc;
    bm_llm_moe_w4a16_weights w;
    layer_fixture *layers;
    bm_moe_layer_w4a16_weights *layer_w_arr;
    NSMutableArray<id<MTLBuffer>> *owned;
} llm_fixture;

static void init_llm_fixture(id<MTLDevice> dev, const bm_llm_moe_w4a16_desc *d,
                             int tied_w4, int alias_moe_pair, rng_state *rng,
                             llm_fixture *f)
{
    memset(&f->w, 0, sizeof f->w);
    f->desc = *d;
    f->owned = [NSMutableArray new];
    f->layers = calloc(d->num_layers, sizeof(layer_fixture));
    f->layer_w_arr = calloc(d->num_layers, sizeof(bm_moe_layer_w4a16_weights));

    const uint32_t H = d->layer.hidden_dim;
    const uint32_t V = d->vocab_size;
    const uint32_t gs = d->layer.attn_group_size;

    id<MTLBuffer> nf = make_shared_buf(dev, (size_t)H * 2u, f->owned);
    fill_f16_buf(nf, H, rng, 0.85f, 1.15f);
    f->w.norm_final_w = (__bridge void *)nf;

    float lm_sc = 0.25f / sqrtf((float)H);
    if (d->lm_head_is_fp16) {
        id<MTLBuffer> lw =
            make_shared_buf(dev, (size_t)V * H * 2u, f->owned);
        fill_f16_buf(lw, (size_t)V * H, rng, -0.4f, 0.4f);
        f->w.lm_head_w = (__bridge void *)lw;
    } else {
        id<MTLBuffer> lw =
            make_shared_buf(dev, bm_qgemm_w_bytes(V, H), f->owned);
        id<MTLBuffer> ls =
            make_shared_buf(dev, bm_qgemm_scales_count(V, H, gs) * 2u, f->owned);
        id<MTLBuffer> lz =
            d->lm_head_has_zeros
                ? make_shared_buf(dev, bm_qgemm_zeros_bytes(V, H, gs), f->owned)
                : nil;
        fill_w4a16(lw, ls, lz, V, H, gs, d->lm_head_has_zeros, rng, lm_sc);
        f->w.lm_head_w = (__bridge void *)lw;
        f->w.lm_head_s = (__bridge void *)ls;
        f->w.lm_head_z = (__bridge void *)lz;
    }

    if (tied_w4 && d->embed_is_w4a16 && !d->lm_head_is_fp16) {
        f->w.embed_w = f->w.lm_head_w;
        f->w.embed_s = f->w.lm_head_s;
        f->w.embed_z = f->w.lm_head_z;
    } else if (d->embed_is_w4a16) {
        id<MTLBuffer> ew =
            make_shared_buf(dev, bm_qgemm_w_bytes(V, H), f->owned);
        id<MTLBuffer> es =
            make_shared_buf(dev, bm_qgemm_scales_count(V, H, gs) * 2u, f->owned);
        id<MTLBuffer> ez =
            d->lm_head_has_zeros
                ? make_shared_buf(dev, bm_qgemm_zeros_bytes(V, H, gs), f->owned)
                : nil;
        fill_w4a16(ew, es, ez, V, H, gs, d->lm_head_has_zeros, rng, 0.08f);
        f->w.embed_w = (__bridge void *)ew;
        f->w.embed_s = (__bridge void *)es;
        f->w.embed_z = (__bridge void *)ez;
    } else {
        id<MTLBuffer> ew = make_shared_buf(dev, (size_t)V * H * 2u, f->owned);
        fill_f16_buf(ew, (size_t)V * H, rng, -0.5f, 0.5f);
        f->w.embed_w = (__bridge void *)ew;
    }

    for (uint32_t l = 0u; l < d->num_layers; l++) {
        init_layer_fixture(dev, &d->layer, rng, &f->layers[l]);
        f->layer_w_arr[l] = f->layers[l].w;
        if (alias_moe_pair && l > 0u && (l & 1u) == 1u) {
            // Alias MoE weights to exercise layer deduplication.
            f->layer_w_arr[l].moe = f->layers[l - 1u].w.moe;
        }
    }
    f->w.layers = f->layer_w_arr;
}

static void free_llm_fixture(llm_fixture *f)
{
    if (f->layers != NULL) {
        for (uint32_t l = 0u; l < f->desc.num_layers; l++) {
            f->layers[l].owned = nil;
        }
        free(f->layers);
        f->layers = NULL;
    }
    free(f->layer_w_arr);
    f->layer_w_arr = NULL;
    f->owned = nil;
    memset(&f->w, 0, sizeof f->w);
}

static void ref_embed_tokens(const bm_llm_moe_w4a16_desc *d,
                             const bm_llm_moe_w4a16_weights *w,
                             const uint32_t *tokens, uint32_t n, double *out)
{
    const uint32_t H = d->layer.hidden_dim;
    const uint32_t gs = d->layer.attn_group_size;
    if (!d->embed_is_w4a16) {
        const uint16_t *ew =
            (const uint16_t *)((__bridge id<MTLBuffer>)w->embed_w).contents;
        for (uint32_t s = 0u; s < n; s++) {
            const uint16_t *r = ew + (size_t)tokens[s] * H;
            for (uint32_t c = 0u; c < H; c++) {
                out[(size_t)s * H + c] = (double)f16_to_f32(r[c]);
            }
        }
    } else {
        const uint8_t *ew =
            (const uint8_t *)((__bridge id<MTLBuffer>)w->embed_w).contents;
        const uint16_t *es =
            (const uint16_t *)((__bridge id<MTLBuffer>)w->embed_s).contents;
        const uint8_t *ez =
            (w->embed_z != NULL)
                ? (const uint8_t *)((__bridge id<MTLBuffer>)w->embed_z).contents
                : NULL;
        for (uint32_t s = 0u; s < n; s++) {
            ref_dequant_w4a16_row(ew, es, ez, tokens[s], H, gs, ez != NULL,
                                  out + (size_t)s * H);
            for (uint32_t c = 0u; c < H; c++) {
                out[(size_t)s * H + c] =
                    (double)f16_to_f32(f32_to_f16((float)out[(size_t)s * H + c]));
            }
        }
    }
}

static void ref_lm_head(const bm_llm_moe_w4a16_desc *d,
                        const bm_llm_moe_w4a16_weights *w,
                        const double *h_final, uint32_t rows,
                        double *logits_out)
{
    const uint32_t H = d->layer.hidden_dim;
    const uint32_t V = d->vocab_size;
    const uint16_t *nfw =
        (const uint16_t *)((__bridge id<MTLBuffer>)w->norm_final_w).contents;
    double *hn = malloc((size_t)rows * H * sizeof(double));
    ref_rmsnorm(h_final, nfw, rows, H, d->layer.eps, hn);
    if (d->lm_head_is_fp16) {
        const uint16_t *lw =
            (const uint16_t *)((__bridge id<MTLBuffer>)w->lm_head_w).contents;
        ref_f16_gemm(hn, lw, rows, V, H, logits_out);
    } else {
        const uint8_t *lw =
            (const uint8_t *)((__bridge id<MTLBuffer>)w->lm_head_w).contents;
        const uint16_t *ls =
            (const uint16_t *)((__bridge id<MTLBuffer>)w->lm_head_s).contents;
        const uint8_t *lz =
            d->lm_head_has_zeros
                ? (const uint8_t *)((__bridge id<MTLBuffer>)w->lm_head_z)
                      .contents
                : NULL;
        ref_qgemm(hn, lw, ls, lz, rows, V, H, d->layer.attn_group_size,
                  d->lm_head_has_zeros, logits_out);
    }
    free(hn);
}

// ---------------------------------------------------------------------------
// HW Test 1: Single-Layer Qwen3 (q_dim != H, QK-norm) & Mixtral Parity
// ---------------------------------------------------------------------------

static void test_single_layer_case(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                   const bm_moe_layer_w4a16_desc *d,
                                   uint32_t prefill_len, uint32_t decode_steps,
                                   uint64_t seed, const char *tag)
{
    rng_state rng = {.s = seed};
    layer_fixture fx;
    init_layer_fixture(dev, d, &rng, &fx);

    bm_moe_layer_w4a16 *layer = NULL;
    char msg[256] = {0};
    bm_status st = bm_moe_layer_w4a16_create(
        (__bridge void *)dev, (__bridge void *)q, d, &fx.w, &layer, msg,
        sizeof msg);
    CHECK_STATUS(st, BM_OK, tag);
    if (st != BM_OK) return;

    const uint32_t H = d->hidden_dim;
    const size_t kv_elems =
        (size_t)d->heads_kv * d->max_seq_len * d->head_dim;
    const size_t kv_bytes = kv_elems * 2u;

    id<MTLBuffer> x_buf = make_shared_buf(dev, (size_t)prefill_len * H * 2u, nil);
    id<MTLBuffer> out_gpu =
        make_shared_buf(dev, (size_t)prefill_len * H * 2u, nil);
    id<MTLBuffer> out_het =
        make_shared_buf(dev, (size_t)prefill_len * H * 2u, nil);
    id<MTLBuffer> out_auto =
        make_shared_buf(dev, (size_t)prefill_len * H * 2u, nil);
    id<MTLBuffer> k_gpu = make_shared_buf(dev, kv_bytes, nil);
    id<MTLBuffer> v_gpu = make_shared_buf(dev, kv_bytes, nil);
    id<MTLBuffer> k_het = make_shared_buf(dev, kv_bytes, nil);
    id<MTLBuffer> v_het = make_shared_buf(dev, kv_bytes, nil);
    id<MTLBuffer> k_auto = make_shared_buf(dev, kv_bytes, nil);
    id<MTLBuffer> v_auto = make_shared_buf(dev, kv_bytes, nil);

    double *x_ref = malloc((size_t)prefill_len * H * sizeof(double));
    double *out_ref = malloc((size_t)prefill_len * H * sizeof(double));
    double *k_ref = calloc(kv_elems, sizeof(double));
    double *v_ref = calloc(kv_elems, sizeof(double));

    fill_f16_buf(x_buf, (size_t)prefill_len * H, &rng, -0.6f, 0.6f);
    for (size_t i = 0u; i < (size_t)prefill_len * H; i++) {
        x_ref[i] = (double)f16_to_f32(((uint16_t *)x_buf.contents)[i]);
    }

    // Prefill GPU, HETERO, AUTO + double ref.
    ref_moe_layer_strided(d, &fx.w, x_ref, prefill_len, 0u, k_ref, v_ref,
                          out_ref);

    st = bm_moe_layer_w4a16_run(
        layer, (__bridge void *)x_buf, (__bridge void *)k_gpu,
        (__bridge void *)v_gpu, (__bridge void *)out_gpu, prefill_len, 0u,
        BM_LLM_MOE_GPU, NULL);
    CHECK_STATUS(st, BM_OK, "layer prefill gpu");
    check_f16_arr((uint16_t *)out_gpu.contents, out_ref, (size_t)prefill_len * H,
                  2e-2, 2e-2, tag);

    st = bm_moe_layer_w4a16_run(
        layer, (__bridge void *)x_buf, (__bridge void *)k_het,
        (__bridge void *)v_het, (__bridge void *)out_het, prefill_len, 0u,
        BM_LLM_MOE_HETERO, NULL);
    CHECK_STATUS(st, BM_OK, "layer prefill hetero");
    check_f16_arr((uint16_t *)out_het.contents, out_ref, (size_t)prefill_len * H,
                  2e-2, 2e-2, tag);

    st = bm_moe_layer_w4a16_run(
        layer, (__bridge void *)x_buf, (__bridge void *)k_auto,
        (__bridge void *)v_auto, (__bridge void *)out_auto, prefill_len, 0u,
        BM_LLM_MOE_AUTO, NULL);
    CHECK_STATUS(st, BM_OK, "layer prefill auto");
    check_f16_arr((uint16_t *)out_auto.contents, out_ref,
                  (size_t)prefill_len * H, 2e-2, 2e-2, tag);

    // Multi-step decode, including in-place aliasing (out == x) and caller CB.
    for (uint32_t step = 0u; step < decode_steps; step++) {
        uint32_t pos = prefill_len + step;
        fill_f16_buf(x_buf, H, &rng, -0.6f, 0.6f);
        for (uint32_t i = 0u; i < H; i++) {
            x_ref[i] = (double)f16_to_f32(((uint16_t *)x_buf.contents)[i]);
        }
        ref_moe_layer_strided(d, &fx.w, x_ref, 1u, pos, k_ref, v_ref, out_ref);

        if (step == 0u) {
            // Test caller command buffer encode.
            id<MTLCommandBuffer> cb = [q commandBuffer];
            st = bm_moe_layer_w4a16_encode(
                layer, (__bridge void *)cb, (__bridge void *)x_buf,
                (__bridge void *)k_gpu, (__bridge void *)v_gpu,
                (__bridge void *)out_gpu, 1u, pos);
            CHECK_STATUS(st, BM_OK, "layer decode encode");
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted,
                  "caller CB completed");
            check_f16_arr((uint16_t *)out_gpu.contents, out_ref, H, 2e-2, 2e-2,
                          "layer decode encode vs ref");
        } else if (step == 1u) {
            // Test out == x in-place aliasing.
            memcpy(out_gpu.contents, x_buf.contents, (size_t)H * 2u);
            st = bm_moe_layer_w4a16_run(
                layer, (__bridge void *)out_gpu, (__bridge void *)k_gpu,
                (__bridge void *)v_gpu, (__bridge void *)out_gpu, 1u, pos,
                BM_LLM_MOE_GPU, NULL);
            CHECK_STATUS(st, BM_OK, "layer decode alias");
            check_f16_arr((uint16_t *)out_gpu.contents, out_ref, H, 2e-2, 2e-2,
                          "layer decode alias vs ref");
        } else {
            st = bm_moe_layer_w4a16_run(
                layer, (__bridge void *)x_buf, (__bridge void *)k_gpu,
                (__bridge void *)v_gpu, (__bridge void *)out_gpu, 1u, pos,
                BM_LLM_MOE_GPU, NULL);
            CHECK_STATUS(st, BM_OK, "layer decode gpu");
            check_f16_arr((uint16_t *)out_gpu.contents, out_ref, H, 2e-2, 2e-2,
                          "layer decode gpu vs ref");
        }

        st = bm_moe_layer_w4a16_run(
            layer, (__bridge void *)x_buf, (__bridge void *)k_het,
            (__bridge void *)v_het, (__bridge void *)out_het, 1u, pos,
            BM_LLM_MOE_HETERO, NULL);
        CHECK_STATUS(st, BM_OK, "layer decode hetero");
        check_f16_arr((uint16_t *)out_het.contents, out_ref, H, 2e-2, 2e-2,
                      "layer decode hetero vs ref");
    }

    free(x_ref);
    free(out_ref);
    free(k_ref);
    free(v_ref);
    bm_moe_layer_w4a16_free(layer);
}

static void test_single_layer_qwen3_and_mixtral(id<MTLDevice> dev,
                                                id<MTLCommandQueue> q)
{
    // 1) Qwen3-style decoupled q_dim (256) != hidden_dim (128), QK-norm ON,
    //    head_dim = 64, HALF_SPLIT, gs = 32, has_zeros = 1.
    bm_moe_layer_w4a16_desc q3_64 = {
        .hidden_dim = 128u,
        .heads_q = 4u,
        .heads_kv = 2u,
        .head_dim = 64u,
        .attn_group_size = 32u,
        .attn_has_zeros = 1,
        .has_qk_norm = 1,
        .max_seq_len = 64u,
        .eps = 1e-6f,
        .rope_theta = 1000000.0f,
        .rope_layout = BM_ROPE_HALF_SPLIT,
        .moe =
            {
                .hidden = 128u,
                .inter = 128u,
                .num_experts = 8u,
                .top_k = 2u,
                .group_size = 32u,
                .has_zeros = 1,
                .router_mode = BM_MOE_ROUTER_SOFTMAX_TOPK,
                .renorm = 1,
            },
    };
    test_single_layer_case(dev, q, &q3_64, 7u, 4u, 0x1001ull,
                           "qwen3 d64 gs32 z1 half");

    // 2) Qwen3-style decoupled q_dim (512) != hidden_dim (256), QK-norm ON,
    //    head_dim = 128, INTERLEAVED, gs = 64, has_zeros = 0 (symmetric).
    bm_moe_layer_w4a16_desc q3_128 = {
        .hidden_dim = 256u,
        .heads_q = 4u,
        .heads_kv = 2u,
        .head_dim = 128u,
        .attn_group_size = 64u,
        .attn_has_zeros = 0,
        .has_qk_norm = 1,
        .max_seq_len = 64u,
        .eps = 1e-6f,
        .rope_theta = 500000.0f,
        .rope_layout = BM_ROPE_INTERLEAVED,
        .moe =
            {
                .hidden = 256u,
                .inter = 128u,
                .num_experts = 8u,
                .top_k = 3u,
                .group_size = 64u,
                .has_zeros = 0,
                .router_mode = BM_MOE_ROUTER_SOFTMAX_TOPK,
                .renorm = 1,
            },
    };
    test_single_layer_case(dev, q, &q3_128, 9u, 3u, 0x2002ull,
                           "qwen3 d128 gs64 z0 inter");

    // 3) Mixtral-style equal q_dim (256) == hidden_dim (256), QK-norm OFF,
    //    head_dim = 128, gs = 128, has_zeros = 1, TOPK_SOFTMAX.
    bm_moe_layer_w4a16_desc mx_128 = {
        .hidden_dim = 256u,
        .heads_q = 2u,
        .heads_kv = 1u,
        .head_dim = 128u,
        .attn_group_size = 128u,
        .attn_has_zeros = 1,
        .has_qk_norm = 0,
        .max_seq_len = 64u,
        .eps = 1e-5f,
        .rope_theta = 1000000.0f,
        .rope_layout = BM_ROPE_HALF_SPLIT,
        .moe =
            {
                .hidden = 256u,
                .inter = 256u,
                .num_experts = 4u,
                .top_k = 2u,
                .group_size = 128u,
                .has_zeros = 1,
                .router_mode = BM_MOE_ROUTER_TOPK_SOFTMAX,
                .renorm = 0,
            },
    };
    test_single_layer_case(dev, q, &mx_128, 16u, 3u, 0x3003ull,
                           "mixtral d128 gs128 z1");
}

// ---------------------------------------------------------------------------
// HW Test 2: Multi-Layer MoE LLM (Strided Prefill, Decode, Argmax, Generate)
// ---------------------------------------------------------------------------

static void test_multilayer_llm_config(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                       const bm_llm_moe_w4a16_desc *d,
                                       int tied_w4, int alias_moe,
                                       uint32_t prompt_len,
                                       uint32_t decode_steps, uint64_t seed,
                                       const char *tag)
{
    rng_state rng = {.s = seed};
    llm_fixture fx;
    init_llm_fixture(dev, d, tied_w4, alias_moe, &rng, &fx);

    bm_llm_moe_w4a16 *llm = NULL;
    char msg[256] = {0};
    bm_status st = bm_llm_moe_w4a16_create(
        (__bridge void *)dev, (__bridge void *)q, d, &fx.w, &llm, msg,
        sizeof msg);
    CHECK_STATUS(st, BM_OK, tag);
    if (st != BM_OK) {
        free_llm_fixture(&fx);
        return;
    }

    const uint32_t L = d->num_layers;
    const uint32_t H = d->layer.hidden_dim;
    const uint32_t V = d->vocab_size;
    const size_t kv_elems =
        (size_t)d->layer.heads_kv * d->layer.max_seq_len * d->layer.head_dim;
    const size_t kv_bytes = kv_elems * 2u;

    NSMutableArray<id<MTLBuffer>> *kv_hold = [NSMutableArray new];
    void **k_gpu = calloc(L, sizeof(void *));
    void **v_gpu = calloc(L, sizeof(void *));
    void **k_het = calloc(L, sizeof(void *));
    void **v_het = calloc(L, sizeof(void *));
    void **k_nom = calloc(L, sizeof(void *));
    void **v_nom = calloc(L, sizeof(void *));
    void **k_gen = calloc(L, sizeof(void *));
    void **v_gen = calloc(L, sizeof(void *));
    double **k_ref = calloc(L, sizeof(double *));
    double **v_ref = calloc(L, sizeof(double *));

    for (uint32_t l = 0u; l < L; l++) {
        k_gpu[l] = (__bridge void *)make_shared_buf(dev, kv_bytes, kv_hold);
        v_gpu[l] = (__bridge void *)make_shared_buf(dev, kv_bytes, kv_hold);
        k_het[l] = (__bridge void *)make_shared_buf(dev, kv_bytes, kv_hold);
        v_het[l] = (__bridge void *)make_shared_buf(dev, kv_bytes, kv_hold);
        k_nom[l] = (__bridge void *)make_shared_buf(dev, kv_bytes, kv_hold);
        v_nom[l] = (__bridge void *)make_shared_buf(dev, kv_bytes, kv_hold);
        k_gen[l] = (__bridge void *)make_shared_buf(dev, kv_bytes, kv_hold);
        v_gen[l] = (__bridge void *)make_shared_buf(dev, kv_bytes, kv_hold);
        k_ref[l] = calloc(kv_elems, sizeof(double));
        v_ref[l] = calloc(kv_elems, sizeof(double));
    }

    uint32_t *prompt = malloc((size_t)prompt_len * sizeof(uint32_t));
    for (uint32_t i = 0u; i < prompt_len; i++) {
        prompt[i] = (uint32_t)(rng_next(&rng) % V);
    }

    id<MTLBuffer> logits_gpu =
        make_shared_buf(dev, (size_t)prompt_len * V * 2u, kv_hold);
    id<MTLBuffer> logits_het =
        make_shared_buf(dev, (size_t)prompt_len * V * 2u, kv_hold);

    double *h_cur = malloc((size_t)prompt_len * H * sizeof(double));
    double *h_nxt = malloc((size_t)prompt_len * H * sizeof(double));
    double *ref_logits = malloc((size_t)prompt_len * V * sizeof(double));

    // Double reference prefill.
    ref_embed_tokens(d, &fx.w, prompt, prompt_len, h_cur);
    for (uint32_t l = 0u; l < L; l++) {
        ref_moe_layer_strided(&d->layer, &fx.w.layers[l], h_cur, prompt_len, 0u,
                              k_ref[l], v_ref[l], h_nxt);
        double *t = h_cur;
        h_cur = h_nxt;
        h_nxt = t;
    }
    ref_lm_head(d, &fx.w, h_cur, prompt_len, ref_logits);
    uint32_t ref_tok =
        ref_argmax_row(ref_logits + (size_t)(prompt_len - 1u) * V, V);

    bm_llm_moe_w4a16_kv_cache kv_gpu = {.k = k_gpu, .v = v_gpu};
    bm_llm_moe_w4a16_kv_cache kv_het = {.k = k_het, .v = v_het};
    bm_llm_moe_w4a16_kv_cache kv_nom = {.k = k_nom, .v = v_nom};
    bm_llm_moe_w4a16_kv_cache kv_gen = {.k = k_gen, .v = v_gen};

    // GPU prefill (with logits), HETERO prefill (with logits), GPU argmax-only.
    uint32_t am_gpu = 0u, am_het = 0u, am_nom = 0u;
    st = bm_llm_moe_w4a16_forward(llm, &kv_gpu, prompt, prompt_len, 0u, 0,
                                  (__bridge void *)logits_gpu, &am_gpu,
                                  BM_LLM_MOE_GPU, NULL);
    CHECK_STATUS(st, BM_OK, "llm prefill gpu");
    check_f16_arr((uint16_t *)logits_gpu.contents, ref_logits,
                  (size_t)prompt_len * V, 3e-2, 3e-2, tag);
    CHECK(am_gpu == ref_tok, "%s prefill gpu argmax: got %u ref %u", tag,
          am_gpu, ref_tok);

    st = bm_llm_moe_w4a16_forward(llm, &kv_het, prompt, prompt_len, 0u, 0,
                                  (__bridge void *)logits_het, &am_het,
                                  BM_LLM_MOE_HETERO, NULL);
    CHECK_STATUS(st, BM_OK, "llm prefill hetero");
    check_f16_arr((uint16_t *)logits_het.contents, ref_logits,
                  (size_t)prompt_len * V, 3e-2, 3e-2, tag);
    CHECK(am_het == ref_tok, "%s prefill hetero argmax: got %u ref %u", tag,
          am_het, ref_tok);

    st = bm_llm_moe_w4a16_forward(llm, &kv_nom, prompt, prompt_len, 0u, 1, NULL,
                                  &am_nom, BM_LLM_MOE_GPU, NULL);
    CHECK_STATUS(st, BM_OK, "llm prefill argmax-only");
    CHECK(am_nom == am_gpu, "%s prefill argmax-only: got %u gpu %u", tag,
          am_nom, am_gpu);

    // Step-by-step greedy decode.
    uint32_t *step_toks = calloc(decode_steps, sizeof(uint32_t));
    uint32_t cur_tok = am_gpu;
    for (uint32_t step = 0u; step < decode_steps; step++) {
        step_toks[step] = cur_tok;
        if (step + 1u == decode_steps) break;
        uint32_t pos = prompt_len + step;

        ref_embed_tokens(d, &fx.w, &cur_tok, 1u, h_cur);
        for (uint32_t l = 0u; l < L; l++) {
            ref_moe_layer_strided(&d->layer, &fx.w.layers[l], h_cur, 1u, pos,
                                  k_ref[l], v_ref[l], h_nxt);
            double *t = h_cur;
            h_cur = h_nxt;
            h_nxt = t;
        }
        ref_lm_head(d, &fx.w, h_cur, 1u, ref_logits);
        uint32_t rtok = ref_argmax_row(ref_logits, V);

        uint32_t gtok = 0u, htok = 0u, ntok = 0u;
        st = bm_llm_moe_w4a16_forward(llm, &kv_gpu, &cur_tok, 1u, pos, 1,
                                      (__bridge void *)logits_gpu, &gtok,
                                      BM_LLM_MOE_GPU, NULL);
        CHECK_STATUS(st, BM_OK, "llm decode gpu");
        check_f16_arr((uint16_t *)logits_gpu.contents, ref_logits, V, 3e-2,
                      3e-2, "llm decode gpu logits");

        st = bm_llm_moe_w4a16_forward(llm, &kv_het, &cur_tok, 1u, pos, 1,
                                      (__bridge void *)logits_het, &htok,
                                      BM_LLM_MOE_HETERO, NULL);
        CHECK_STATUS(st, BM_OK, "llm decode hetero");
        check_f16_arr((uint16_t *)logits_het.contents, ref_logits, V, 3e-2,
                      3e-2, "llm decode hetero logits");

        st = bm_llm_moe_w4a16_forward(llm, &kv_nom, &cur_tok, 1u, pos, 1, NULL,
                                      &ntok, BM_LLM_MOE_GPU, NULL);
        CHECK_STATUS(st, BM_OK, "llm decode argmax-only");
        CHECK(gtok == rtok && htok == rtok && ntok == gtok,
              "%s decode step %u: g=%u h=%u n=%u ref=%u", tag, step, gtok,
              htok, ntok, rtok);
        cur_tok = gtok;
    }

    // Verify bm_llm_moe_w4a16_generate greedy matches step-by-step exactly.
    uint32_t *gen_toks = calloc(decode_steps, sizeof(uint32_t));
    bm_llm_sample_params greedy = {
        .temperature = 0.0f, .top_k = 0u, .top_p = 1.0f, .seed = 0u};
    double pref_ns = 0.0, dec_ns = 0.0;
    st = bm_llm_moe_w4a16_generate(llm, &kv_gen, prompt, prompt_len,
                                   decode_steps, &greedy, BM_LLM_MOE_GPU,
                                   gen_toks, &pref_ns, &dec_ns);
    CHECK_STATUS(st, BM_OK, "llm generate greedy");
    CHECK(pref_ns > 0.0 && dec_ns >= 0.0, "generate timing recorded");
    for (uint32_t i = 0u; i < decode_steps; i++) {
        CHECK(gen_toks[i] == step_toks[i],
              "%s generate greedy[%u]: got %u expected %u", tag, i, gen_toks[i],
              step_toks[i]);
    }

    // Verify seeded sampling determinism (temperature + top-k + top-p).
    uint32_t *samp_a = calloc(decode_steps, sizeof(uint32_t));
    uint32_t *samp_b = calloc(decode_steps, sizeof(uint32_t));
    bm_llm_sample_params samp = {.temperature = 0.8f,
                                 .top_k = 16u,
                                 .top_p = 0.9f,
                                 .seed = 0xCAFEBABEull};
    st = bm_llm_moe_w4a16_generate(llm, &kv_gen, prompt, prompt_len,
                                   decode_steps, &samp, BM_LLM_MOE_AUTO, samp_a,
                                   NULL, NULL);
    CHECK_STATUS(st, BM_OK, "llm generate sampled A");
    st = bm_llm_moe_w4a16_generate(llm, &kv_gen, prompt, prompt_len,
                                   decode_steps, &samp, BM_LLM_MOE_AUTO, samp_b,
                                   NULL, NULL);
    CHECK_STATUS(st, BM_OK, "llm generate sampled B");
    for (uint32_t i = 0u; i < decode_steps; i++) {
        CHECK(samp_a[i] < V && samp_a[i] == samp_b[i],
              "%s sampled determinism[%u]: a=%u b=%u", tag, i, samp_a[i],
              samp_b[i]);
    }

    free(samp_a);
    free(samp_b);
    free(gen_toks);
    free(step_toks);
    free(prompt);
    free(h_cur);
    free(h_nxt);
    free(ref_logits);
    for (uint32_t l = 0u; l < L; l++) {
        free(k_ref[l]);
        free(v_ref[l]);
    }
    free(k_gpu);
    free(v_gpu);
    free(k_het);
    free(v_het);
    free(k_nom);
    free(v_nom);
    free(k_gen);
    free(v_gen);
    free(k_ref);
    free(v_ref);
    bm_llm_moe_w4a16_free(llm);
    free_llm_fixture(&fx);
}

static void test_multilayer_llm_strided_and_generate(id<MTLDevice> dev,
                                                     id<MTLCommandQueue> q)
{
    // 1) 3-layer Qwen3-style (q_dim=256 != H=128, has_qk_norm=1), tied W4A16
    //    embed + LM head (affine), prime vocab V=137, aliased MoE weights.
    bm_llm_moe_w4a16_desc q3 = {
        .layer =
            {
                .hidden_dim = 128u,
                .heads_q = 4u,
                .heads_kv = 2u,
                .head_dim = 64u,
                .attn_group_size = 32u,
                .attn_has_zeros = 1,
                .has_qk_norm = 1,
                .max_seq_len = 64u,
                .eps = 1e-6f,
                .rope_theta = 1000000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .moe =
                    {
                        .hidden = 128u,
                        .inter = 128u,
                        .num_experts = 8u,
                        .top_k = 2u,
                        .group_size = 32u,
                        .has_zeros = 1,
                        .router_mode = BM_MOE_ROUTER_SOFTMAX_TOPK,
                        .renorm = 1,
                    },
            },
        .num_layers = 3u,
        .vocab_size = 137u,
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };
    test_multilayer_llm_config(dev, q, &q3, 1, 1, 9u, 5u, 0x4004ull,
                               "qwen3 3L tied w4 V=137");

    // 2) 2-layer Qwen3-style with FP16 embed + FP16 LM head, V=512.
    bm_llm_moe_w4a16_desc q3_f16 = q3;
    q3_f16.num_layers = 2u;
    q3_f16.vocab_size = 512u;
    q3_f16.embed_is_w4a16 = 0;
    q3_f16.lm_head_has_zeros = 0;
    q3_f16.lm_head_is_fp16 = 1;
    test_multilayer_llm_config(dev, q, &q3_f16, 0, 0, 5u, 4u, 0x5005ull,
                               "qwen3 2L fp16 V=512");

    // 3) 2-layer Mixtral-style (q_dim=256 == H=256, has_qk_norm=0),
    //    FP16 embed + W4A16 symmetric LM head, seq_q = 65 (non-tile-aligned).
    bm_llm_moe_w4a16_desc mx = {
        .layer =
            {
                .hidden_dim = 256u,
                .heads_q = 2u,
                .heads_kv = 1u,
                .head_dim = 128u,
                .attn_group_size = 64u,
                .attn_has_zeros = 0,
                .has_qk_norm = 0,
                .max_seq_len = 128u,
                .eps = 1e-5f,
                .rope_theta = 1000000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .moe =
                    {
                        .hidden = 256u,
                        .inter = 128u,
                        .num_experts = 4u,
                        .top_k = 2u,
                        .group_size = 64u,
                        .has_zeros = 0,
                        .router_mode = BM_MOE_ROUTER_TOPK_SOFTMAX,
                        .renorm = 0,
                    },
            },
        .num_layers = 2u,
        .vocab_size = 257u,
        .embed_is_w4a16 = 0,
        .lm_head_has_zeros = 0,
        .lm_head_is_fp16 = 0,
    };
    test_multilayer_llm_config(dev, q, &mx, 0, 0, 65u, 3u, 0x6006ull,
                               "mixtral 2L seq65 V=257");
}

// ---------------------------------------------------------------------------
// HW Test 3: Paged & Quantized KV (NATIVE, I8, Q4 + Atomic ng==1 Bit-Exact)
// ---------------------------------------------------------------------------

static void test_paged_kv_case(id<MTLDevice> dev, id<MTLCommandQueue> q,
                               bm_sdpa_kv_format fmt, uint32_t kv_gs,
                               int kv_hz, uint32_t seq_q, uint32_t head_dim,
                               uint32_t block_size, uint64_t seed,
                               const char *tag)
{
    rng_state rng = {.s = seed};
    bm_llm_moe_w4a16_desc d = {
        .layer =
            {
                .hidden_dim = 128u,
                .heads_q = 4u,
                .heads_kv = 2u,
                .head_dim = head_dim, // q_dim = 256 or 512 != H=128
                .attn_group_size = 32u,
                .attn_has_zeros = 1,
                .has_qk_norm = 1,
                .max_seq_len = 96u,
                .eps = 1e-6f,
                .rope_theta = 1000000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .moe =
                    {
                        .hidden = 128u,
                        .inter = 128u,
                        .num_experts = 8u,
                        .top_k = 2u,
                        .group_size = 32u,
                        .has_zeros = 1,
                        .router_mode = BM_MOE_ROUTER_SOFTMAX_TOPK,
                        .renorm = 1,
                    },
            },
        .num_layers = 2u,
        .vocab_size = 128u,
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };

    const uint32_t batch = 4u;
    const uint32_t max_seq_kv = 64u;
    const uint32_t max_blk_per_seq = max_seq_kv / block_size;
    // Extra unreferenced blocks to poison with NaNs / sentinels.
    const uint32_t num_blocks = batch * max_blk_per_seq + 4u;

    bm_llm_moe_w4a16_paged_kv_desc pd_nat = {
        .batch = batch,
        .seq_q = seq_q,
        .max_seq_kv = max_seq_kv,
        .block_size = block_size,
        .num_blocks = num_blocks,
        .max_blocks_per_seq = max_blk_per_seq,
        .kv_format = BM_SDPA_KV_NATIVE,
        .kv_group_size = 0u,
        .kv_has_zeros = 0,
    };
    bm_llm_moe_w4a16_paged_kv_desc pd = pd_nat;
    pd.kv_format = fmt;
    pd.kv_group_size = (fmt == BM_SDPA_KV_NATIVE) ? 0u : kv_gs;
    pd.kv_has_zeros = (fmt == BM_SDPA_KV_NATIVE) ? 0 : kv_hz;

    llm_fixture fx;
    init_llm_fixture(dev, &d, 1, 0, &rng, &fx);

    bm_llm_moe_w4a16 *llm = NULL;
    char msg[256] = {0};
    bm_status st = bm_llm_moe_w4a16_create(
        (__bridge void *)dev, (__bridge void *)q, &d, &fx.w, &llm, msg,
        sizeof msg);
    CHECK_STATUS(st, BM_OK, tag);
    if (st != BM_OK) {
        free_llm_fixture(&fx);
        return;
    }

    const uint32_t L = d.num_layers;
    const uint32_t H = d.layer.hidden_dim;
    const uint32_t Hkv = d.layer.heads_kv;
    const uint32_t D = d.layer.head_dim;
    const uint32_t V = d.vocab_size;
    const size_t total_toks = (size_t)num_blocks * Hkv * block_size;

    // Heterogeneous seq_lens including padded inactive slot (seq_lens[2] == 0)
    // and cross-block boundary when seq_q == 4 (pos = 14,15,16,17).
    uint32_t seq_lens[4] = {
        (seq_q == 1u) ? 17u : 18u, // crosses block_size=16 when seq_q==4
        (seq_q == 1u) ? 5u : 7u,   // starts at odd slot (tests ng==1 nibbles!)
        0u,                        // inactive / padded slot
        (seq_q == 1u) ? 33u : 35u, // spans 3 blocks
    };
    // Scrambled physical block table leaving blocks [0, 3, num_blocks-1] unused.
    uint32_t *bt = calloc((size_t)batch * max_blk_per_seq, sizeof(uint32_t));
    uint32_t next_blk = 1u;
    for (uint32_t b = 0u; b < batch; b++) {
        for (uint32_t lb = 0u; lb < max_blk_per_seq; lb++) {
            if (next_blk == 3u) next_blk++;
            bt[(size_t)b * max_blk_per_seq + lb] = next_blk++;
        }
    }
    id<MTLBuffer> bt_buf =
        make_shared_buf(dev, (size_t)batch * max_blk_per_seq * 4u, nil);
    id<MTLBuffer> sl_buf = make_shared_buf(dev, (size_t)batch * 4u, nil);
    memcpy(bt_buf.contents, bt, (size_t)batch * max_blk_per_seq * 4u);
    memcpy(sl_buf.contents, seq_lens, (size_t)batch * 4u);

    // Pre-populate historical KV prefix (0 .. seq_lens[b] - seq_q) in FP16,
    // poisoning ALL unreferenced blocks and trailing slots with 0x7e00 (NaN)
    // in NATIVE and 0xA5 sentinel nibbles in quantized zeros_u4!
    NSMutableArray<id<MTLBuffer>> *hold = [NSMutableArray new];
    void *kn_arr[2], *vn_arr[2];
    void *pk_arr[2] = {NULL, NULL}, *pv_arr[2] = {NULL, NULL};
    void *pks_arr[2] = {NULL, NULL}, *pvs_arr[2] = {NULL, NULL};
    void *pkz_arr[2] = {NULL, NULL}, *pvz_arr[2] = {NULL, NULL};

    uint16_t *hist_k[2] = {NULL, NULL};
    uint16_t *hist_v[2] = {NULL, NULL};
    uint8_t *orig_kz[2] = {NULL, NULL};
    uint8_t *orig_vz[2] = {NULL, NULL};
    uint8_t *written_slot = calloc(total_toks, 1u);

    for (uint32_t b = 0u; b < batch; b++) {
        uint32_t sl = seq_lens[b];
        if (sl < seq_q) continue;
        for (uint32_t qi = 0u; qi < seq_q; qi++) {
            uint32_t pos = (sl - seq_q) + qi;
            uint32_t lblk = pos / block_size;
            uint32_t slot = pos - lblk * block_size;
            uint32_t pblk = bt[(size_t)b * max_blk_per_seq + lblk];
            for (uint32_t kh = 0u; kh < Hkv; kh++) {
                size_t ti = ((size_t)pblk * Hkv + kh) * block_size + slot;
                written_slot[ti] = 1u;
            }
        }
    }

    const uint32_t ng = (fmt == BM_SDPA_KV_NATIVE) ? 0u : (D / kv_gs);
    const size_t q_row_bytes =
        (fmt == BM_SDPA_KV_NATIVE) ? (D * 2u) : (fmt == BM_SDPA_KV_I8 ? D : (D / 2u));
    const size_t s_bytes = (size_t)total_toks * ng * 2u;
    const size_t z_bytes =
        (fmt == BM_SDPA_KV_I8)
            ? ((size_t)total_toks * ng)
            : (fmt == BM_SDPA_KV_Q4 ? (((size_t)total_toks * ng + 1u) / 2u) : 0u);

    for (uint32_t l = 0u; l < L; l++) {
        // Fill historical FP16 cache cleanly for valid prefix slots (and finite
        // values in all slots for bm_sdpa_quantize_kv_*), plus NaN-poisoned
        // native copy for unreferenced slots.
        hist_k[l] = malloc(total_toks * D * 2u);
        hist_v[l] = malloc(total_toks * D * 2u);
        id<MTLBuffer> kn = make_shared_buf(dev, total_toks * D * 2u, hold);
        id<MTLBuffer> vn = make_shared_buf(dev, total_toks * D * 2u, hold);
        uint16_t *knp = (uint16_t *)kn.contents;
        uint16_t *vnp = (uint16_t *)vn.contents;
        // Poison entire native cache with quiet NaN 0x7e00 first.
        for (size_t i = 0u; i < total_toks * D; i++) {
            knp[i] = 0x7e00u;
            vnp[i] = 0x7e00u;
            hist_k[l][i] = f32_to_f16(rng_f32(&rng, -0.5f, 0.5f));
            hist_v[l][i] = f32_to_f16(rng_f32(&rng, -0.5f, 0.5f));
        }
        // Copy valid historical prefix into native cache.
        for (uint32_t b = 0u; b < batch; b++) {
            uint32_t sl = seq_lens[b];
            if (sl < seq_q) continue;
            for (uint32_t pos = 0u; pos < sl - seq_q; pos++) {
                uint32_t lblk = pos / block_size;
                uint32_t slot = pos - lblk * block_size;
                uint32_t pblk = bt[(size_t)b * max_blk_per_seq + lblk];
                for (uint32_t kh = 0u; kh < Hkv; kh++) {
                    size_t ti = ((size_t)pblk * Hkv + kh) * block_size + slot;
                    memcpy(knp + ti * D, hist_k[l] + ti * D, D * 2u);
                    memcpy(vnp + ti * D, hist_v[l] + ti * D, D * 2u);
                }
            }
        }
        kn_arr[l] = (__bridge void *)kn;
        vn_arr[l] = (__bridge void *)vn;

        if (fmt == BM_SDPA_KV_NATIVE) {
            id<MTLBuffer> kq = make_shared_buf(dev, total_toks * D * 2u, hold);
            id<MTLBuffer> vq = make_shared_buf(dev, total_toks * D * 2u, hold);
            memcpy(kq.contents, knp, total_toks * D * 2u);
            memcpy(vq.contents, vnp, total_toks * D * 2u);
            pk_arr[l] = (__bridge void *)kq;
            pv_arr[l] = (__bridge void *)vq;
        } else {
            id<MTLBuffer> kq =
                make_shared_buf(dev, total_toks * q_row_bytes, hold);
            id<MTLBuffer> vq =
                make_shared_buf(dev, total_toks * q_row_bytes, hold);
            id<MTLBuffer> ks = make_shared_buf(dev, s_bytes, hold);
            id<MTLBuffer> vs = make_shared_buf(dev, s_bytes, hold);
            id<MTLBuffer> kz = kv_hz ? make_shared_buf(dev, z_bytes, hold) : nil;
            id<MTLBuffer> vz = kv_hz ? make_shared_buf(dev, z_bytes, hold) : nil;
            if (fmt == BM_SDPA_KV_I8) {
                CHECK_STATUS(bm_sdpa_quantize_kv_i8(
                                 num_blocks, Hkv, block_size, D, kv_gs, kv_hz,
                                 hist_k[l], (uint8_t *)kq.contents,
                                 (uint16_t *)ks.contents,
                                 kv_hz ? (uint8_t *)kz.contents : NULL),
                             BM_OK, "seed quant i8 k");
                CHECK_STATUS(bm_sdpa_quantize_kv_i8(
                                 num_blocks, Hkv, block_size, D, kv_gs, kv_hz,
                                 hist_v[l], (uint8_t *)vq.contents,
                                 (uint16_t *)vs.contents,
                                 kv_hz ? (uint8_t *)vz.contents : NULL),
                             BM_OK, "seed quant i8 v");
            } else {
                CHECK_STATUS(bm_sdpa_quantize_kv_q4(
                                 num_blocks, Hkv, block_size, D, kv_gs, kv_hz,
                                 hist_k[l], (uint8_t *)kq.contents,
                                 (uint16_t *)ks.contents,
                                 kv_hz ? (uint8_t *)kz.contents : NULL),
                             BM_OK, "seed quant q4 k");
                CHECK_STATUS(bm_sdpa_quantize_kv_q4(
                                 num_blocks, Hkv, block_size, D, kv_gs, kv_hz,
                                 hist_v[l], (uint8_t *)vq.contents,
                                 (uint16_t *)vs.contents,
                                 kv_hz ? (uint8_t *)vz.contents : NULL),
                             BM_OK, "seed quant q4 v");
            }
            if (kv_hz) {
                orig_kz[l] = malloc(z_bytes);
                orig_vz[l] = malloc(z_bytes);
                memcpy(orig_kz[l], kz.contents, z_bytes);
                memcpy(orig_vz[l], vz.contents, z_bytes);
            }
            pk_arr[l] = (__bridge void *)kq;
            pv_arr[l] = (__bridge void *)vq;
            pks_arr[l] = (__bridge void *)ks;
            pvs_arr[l] = (__bridge void *)vs;
            pkz_arr[l] = (__bridge void *)kz;
            pvz_arr[l] = (__bridge void *)vz;
        }
    }

    uint32_t M = batch * seq_q;
    uint32_t *tokens = malloc((size_t)M * sizeof(uint32_t));
    for (uint32_t i = 0u; i < M; i++) {
        tokens[i] = (uint32_t)(rng_next(&rng) % V);
    }

    bm_moe_layer_w4a16 *layer0 = NULL;
    CHECK_STATUS(bm_moe_layer_w4a16_create(
                     (__bridge void *)dev, (__bridge void *)q, &d.layer,
                     &fx.w.layers[0], &layer0, msg, sizeof msg),
                 BM_OK, "paged layer0 create");

    id<MTLBuffer> x0_buf = make_shared_buf(dev, (size_t)M * H * 2u, hold);
    double *x0_ref = malloc((size_t)M * H * sizeof(double));
    ref_embed_tokens(&d, &fx.w, tokens, M, x0_ref);
    for (size_t i = 0u; i < (size_t)M * H; i++) {
        ((uint16_t *)x0_buf.contents)[i] = f32_to_f16((float)x0_ref[i]);
    }
    id<MTLBuffer> out0_nat = make_shared_buf(dev, (size_t)M * H * 2u, hold);
    id<MTLBuffer> out0_fmt = make_shared_buf(dev, (size_t)M * H * 2u, hold);

    bm_moe_layer_w4a16_paged_kv l0_nat = {
        .k_cache = kn_arr[0],
        .v_cache = vn_arr[0],
        .block_tables = (__bridge void *)bt_buf,
        .seq_lens = (__bridge void *)sl_buf,
    };
    CHECK_STATUS(bm_moe_layer_w4a16_paged_run(
                     layer0, &pd_nat, &l0_nat, (__bridge void *)x0_buf,
                     (__bridge void *)out0_nat, NULL),
                 BM_OK, "layer0 paged native");

    bm_moe_layer_w4a16_paged_kv l0_q = {
        .block_tables = (__bridge void *)bt_buf,
        .seq_lens = (__bridge void *)sl_buf,
    };
    id<MTLBuffer> l0_kq = make_shared_buf(dev, total_toks * q_row_bytes, hold);
    id<MTLBuffer> l0_vq = make_shared_buf(dev, total_toks * q_row_bytes, hold);
    memcpy(l0_kq.contents, ((__bridge id<MTLBuffer>)pk_arr[0]).contents,
           total_toks * q_row_bytes);
    memcpy(l0_vq.contents, ((__bridge id<MTLBuffer>)pv_arr[0]).contents,
           total_toks * q_row_bytes);
    l0_q.k_cache = (__bridge void *)l0_kq;
    l0_q.v_cache = (__bridge void *)l0_vq;
    if (fmt != BM_SDPA_KV_NATIVE) {
        id<MTLBuffer> l0_ks = make_shared_buf(dev, s_bytes, hold);
        id<MTLBuffer> l0_vs = make_shared_buf(dev, s_bytes, hold);
        memcpy(l0_ks.contents, ((__bridge id<MTLBuffer>)pks_arr[0]).contents,
               s_bytes);
        memcpy(l0_vs.contents, ((__bridge id<MTLBuffer>)pvs_arr[0]).contents,
               s_bytes);
        l0_q.k_scales = (__bridge void *)l0_ks;
        l0_q.v_scales = (__bridge void *)l0_vs;
        if (kv_hz) {
            id<MTLBuffer> l0_kz = make_shared_buf(dev, z_bytes, hold);
            id<MTLBuffer> l0_vz = make_shared_buf(dev, z_bytes, hold);
            memcpy(l0_kz.contents,
                   ((__bridge id<MTLBuffer>)pkz_arr[0]).contents, z_bytes);
            memcpy(l0_vz.contents,
                   ((__bridge id<MTLBuffer>)pvz_arr[0]).contents, z_bytes);
            l0_q.k_zeros = (__bridge void *)l0_kz;
            l0_q.v_zeros = (__bridge void *)l0_vz;
        }
    }

    CHECK_STATUS(bm_moe_layer_w4a16_paged_run(
                     layer0, &pd, &l0_q, (__bridge void *)x0_buf,
                     (__bridge void *)out0_fmt, NULL),
                 BM_OK, "layer0 paged quant");

    // BIT-EXACT KV quantization parity check against bm_sdpa_quantize_kv_{i8,q4}
    // on EVERY written token slot AND untouched sibling-nibble check!
    if (fmt != BM_SDPA_KV_NATIVE) {
        // Merge GPU-written FP16 K/V from native run into hist_k[0]/hist_v[0]
        // and run host bm_sdpa_quantize_kv_{i8,q4} to get bit-exact expected!
        uint16_t *ref_k_fp16 = malloc(total_toks * D * 2u);
        uint16_t *ref_v_fp16 = malloc(total_toks * D * 2u);
        memcpy(ref_k_fp16, hist_k[0], total_toks * D * 2u);
        memcpy(ref_v_fp16, hist_v[0], total_toks * D * 2u);
        const uint16_t *knp0 =
            (const uint16_t *)((__bridge id<MTLBuffer>)kn_arr[0]).contents;
        const uint16_t *vnp0 =
            (const uint16_t *)((__bridge id<MTLBuffer>)vn_arr[0]).contents;
        for (size_t ti = 0u; ti < total_toks; ti++) {
            if (written_slot[ti]) {
                memcpy(ref_k_fp16 + ti * D, knp0 + ti * D, D * 2u);
                memcpy(ref_v_fp16 + ti * D, vnp0 + ti * D, D * 2u);
            }
        }
        uint8_t *exp_kq = malloc(total_toks * q_row_bytes);
        uint8_t *exp_vq = malloc(total_toks * q_row_bytes);
        uint16_t *exp_ks = malloc(s_bytes);
        uint16_t *exp_vs = malloc(s_bytes);
        uint8_t *exp_kz = kv_hz ? malloc(z_bytes) : NULL;
        uint8_t *exp_vz = kv_hz ? malloc(z_bytes) : NULL;

        if (fmt == BM_SDPA_KV_I8) {
            CHECK_STATUS(bm_sdpa_quantize_kv_i8(num_blocks, Hkv, block_size, D,
                                                kv_gs, kv_hz, ref_k_fp16,
                                                exp_kq, exp_ks, exp_kz),
                         BM_OK, "ref quant i8 k");
            CHECK_STATUS(bm_sdpa_quantize_kv_i8(num_blocks, Hkv, block_size, D,
                                                kv_gs, kv_hz, ref_v_fp16,
                                                exp_vq, exp_vs, exp_vz),
                         BM_OK, "ref quant i8 v");
        } else {
            CHECK_STATUS(bm_sdpa_quantize_kv_q4(num_blocks, Hkv, block_size, D,
                                                kv_gs, kv_hz, ref_k_fp16,
                                                exp_kq, exp_ks, exp_kz),
                         BM_OK, "ref quant q4 k");
            CHECK_STATUS(bm_sdpa_quantize_kv_q4(num_blocks, Hkv, block_size, D,
                                                kv_gs, kv_hz, ref_v_fp16,
                                                exp_vq, exp_vs, exp_vz),
                         BM_OK, "ref quant q4 v");
        }

        int kq_diff = memcmp(l0_kq.contents, exp_kq, total_toks * q_row_bytes);
        int vq_diff = memcmp(l0_vq.contents, exp_vq, total_toks * q_row_bytes);
        int ks_diff =
            memcmp(((__bridge id<MTLBuffer>)l0_q.k_scales).contents, exp_ks,
                   s_bytes);
        int vs_diff =
            memcmp(((__bridge id<MTLBuffer>)l0_q.v_scales).contents, exp_vs,
                   s_bytes);
        int kz_diff =
            kv_hz
                ? memcmp(((__bridge id<MTLBuffer>)l0_q.k_zeros).contents, exp_kz,
                         z_bytes)
                : 0;
        int vz_diff =
            kv_hz
                ? memcmp(((__bridge id<MTLBuffer>)l0_q.v_zeros).contents, exp_vz,
                         z_bytes)
                : 0;
        CHECK(kq_diff == 0 && vq_diff == 0 && ks_diff == 0 && vs_diff == 0 &&
                  kz_diff == 0 && vz_diff == 0,
              "%s bit-exact KV quant parity failed: kq=%d vq=%d ks=%d vs=%d "
              "kz=%d vz=%d",
              tag, kq_diff, vq_diff, ks_diff, vs_diff, kz_diff, vz_diff);

        free(ref_k_fp16);
        free(ref_v_fp16);
        free(exp_kq);
        free(exp_vq);
        free(exp_ks);
        free(exp_vs);
        free(exp_kz);
        free(exp_vz);
    }

    bm_llm_moe_w4a16_paged_kv_cache pkv_cache = {
        .k_cache = pk_arr,
        .v_cache = pv_arr,
        .k_scales = (fmt == BM_SDPA_KV_NATIVE) ? NULL : pks_arr,
        .v_scales = (fmt == BM_SDPA_KV_NATIVE) ? NULL : pvs_arr,
        .k_zeros = (fmt != BM_SDPA_KV_NATIVE && kv_hz) ? pkz_arr : NULL,
        .v_zeros = (fmt != BM_SDPA_KV_NATIVE && kv_hz) ? pvz_arr : NULL,
        .block_tables = (__bridge void *)bt_buf,
        .seq_lens = (__bridge void *)sl_buf,
    };
    id<MTLBuffer> logits_buf =
        make_shared_buf(dev, (size_t)batch * V * 2u, hold);
    uint32_t am_out[4] = {0u, 0u, 0u, 0u};
    uint32_t am_nom[4] = {0u, 0u, 0u, 0u};
    CHECK_STATUS(bm_llm_moe_w4a16_paged_forward(
                     llm, &pd, &pkv_cache, tokens, 1,
                     (__bridge void *)logits_buf, am_out, NULL),
                 BM_OK, "llm paged forward");

    double *h_cur = malloc((size_t)M * H * sizeof(double));
    double *h_nxt = malloc((size_t)M * H * sizeof(double));
    ref_embed_tokens(&d, &fx.w, tokens, M, h_cur);
    for (uint32_t l = 0u; l < L; l++) {
        uint16_t *kd = malloc(total_toks * D * 2u);
        uint16_t *vd = malloc(total_toks * D * 2u);
        if (fmt == BM_SDPA_KV_NATIVE) {
            memcpy(kd, ((__bridge id<MTLBuffer>)pk_arr[l]).contents,
                   total_toks * D * 2u);
            memcpy(vd, ((__bridge id<MTLBuffer>)pv_arr[l]).contents,
                   total_toks * D * 2u);
        } else if (fmt == BM_SDPA_KV_I8) {
            CHECK_STATUS(bm_sdpa_dequantize_kv_i8(
                             num_blocks, Hkv, block_size, D, kv_gs, kv_hz,
                             ((__bridge id<MTLBuffer>)pk_arr[l]).contents,
                             ((__bridge id<MTLBuffer>)pks_arr[l]).contents,
                             kv_hz ? ((__bridge id<MTLBuffer>)pkz_arr[l])
                                         .contents
                                   : NULL,
                             kd),
                         BM_OK, "dequant i8 k");
            CHECK_STATUS(bm_sdpa_dequantize_kv_i8(
                             num_blocks, Hkv, block_size, D, kv_gs, kv_hz,
                             ((__bridge id<MTLBuffer>)pv_arr[l]).contents,
                             ((__bridge id<MTLBuffer>)pvs_arr[l]).contents,
                             kv_hz ? ((__bridge id<MTLBuffer>)pvz_arr[l])
                                         .contents
                                   : NULL,
                             vd),
                         BM_OK, "dequant i8 v");
        } else {
            CHECK_STATUS(bm_sdpa_dequantize_kv_q4(
                             num_blocks, Hkv, block_size, D, kv_gs, kv_hz,
                             ((__bridge id<MTLBuffer>)pk_arr[l]).contents,
                             ((__bridge id<MTLBuffer>)pks_arr[l]).contents,
                             kv_hz ? ((__bridge id<MTLBuffer>)pkz_arr[l])
                                         .contents
                                   : NULL,
                             kd),
                         BM_OK, "dequant q4 k");
            CHECK_STATUS(bm_sdpa_dequantize_kv_q4(
                             num_blocks, Hkv, block_size, D, kv_gs, kv_hz,
                             ((__bridge id<MTLBuffer>)pv_arr[l]).contents,
                             ((__bridge id<MTLBuffer>)pvs_arr[l]).contents,
                             kv_hz ? ((__bridge id<MTLBuffer>)pvz_arr[l])
                                         .contents
                                   : NULL,
                             vd),
                         BM_OK, "dequant q4 v");
        }
        ref_moe_layer_paged(&d.layer, &fx.w.layers[l], &pd, h_cur, bt, seq_lens,
                            kd, vd, h_nxt);
        double *t = h_cur;
        h_cur = h_nxt;
        h_nxt = t;
        free(kd);
        free(vd);
    }
    double *h_last = malloc((size_t)batch * H * sizeof(double));
    for (uint32_t b = 0u; b < batch; b++) {
        memcpy(h_last + (size_t)b * H,
               h_cur + (size_t)(b * seq_q + (seq_q - 1u)) * H,
               (size_t)H * sizeof(double));
    }
    double *ref_log = malloc((size_t)batch * V * sizeof(double));
    ref_lm_head(&d, &fx.w, h_last, batch, ref_log);

    const uint16_t *got_log = (const uint16_t *)logits_buf.contents;
    for (uint32_t b = 0u; b < batch; b++) {
        check_f16_arr(got_log + (size_t)b * V, ref_log + (size_t)b * V, V,
                      4e-2, 4e-2, tag);
        uint32_t exact_am = f16_argmax_row(got_log + (size_t)b * V, V);
        CHECK(am_out[b] == exact_am, "%s batch %u gpu argmax: got %u exact %u",
              tag, b, am_out[b], exact_am);
        if (seq_lens[b] > 0u) {
            uint32_t rtok = ref_argmax_row(ref_log + (size_t)b * V, V);
            double gap = fabs(ref_log[(size_t)b * V + rtok] -
                              ref_log[(size_t)b * V + am_out[b]]);
            CHECK(am_out[b] == rtok || gap <= 4e-2,
                  "%s batch %u argmax vs ref: got %u ref %u gap=%.6g", tag, b,
                  am_out[b], rtok, gap);
        }
    }

    CHECK_STATUS(bm_llm_moe_w4a16_paged_forward(llm, &pd, &pkv_cache, tokens, 1,
                                                NULL, am_nom, NULL),
                 BM_OK, "llm paged argmax-only");
    for (uint32_t b = 0u; b < batch; b++) {
        CHECK(am_nom[b] == am_out[b], "%s argmax-only b=%u: got %u vs %u", tag,
              b, am_nom[b], am_out[b]);
    }

    if (fmt == BM_SDPA_KV_NATIVE) {
        const uint16_t *k0 =
            (const uint16_t *)((__bridge id<MTLBuffer>)pk_arr[0]).contents;
        int intact = 1;
        for (size_t i = 0u; i < (size_t)Hkv * block_size * D; i++) {
            if (k0[i] != 0x7e00u) intact = 0;
        }
        CHECK(intact, "%s unreferenced block 0 untouched", tag);
    }

    free(h_cur);
    free(h_nxt);
    free(h_last);
    free(ref_log);
    free(x0_ref);
    free(tokens);
    free(bt);
    free(written_slot);
    for (uint32_t l = 0u; l < L; l++) {
        free(hist_k[l]);
        free(hist_v[l]);
        free(orig_kz[l]);
        free(orig_vz[l]);
    }
    bm_moe_layer_w4a16_free(layer0);
    bm_llm_moe_w4a16_free(llm);
    free_llm_fixture(&fx);
}

static void test_paged_kv_quant_edge_branches(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    // Exercise all-zero, constant non-zero, and subnormal-scale (0x0001u)
    // branches in llm_moe_qkv_paged_{i8,q4} and verify bit-exact parity with
    // bm_sdpa_quantize_kv_{i8,q4}.
    rng_state rng = {.s = 0x7777ull};
    bm_moe_layer_w4a16_desc d = {
        .hidden_dim = 64u,
        .heads_q = 2u,
        .heads_kv = 2u,
        .head_dim = 64u,
        .attn_group_size = 32u,
        .attn_has_zeros = 0,
        .has_qk_norm = 0,
        .max_seq_len = 32u,
        .eps = 1e-6f,
        .rope_theta = 1000000.0f,
        .rope_layout = BM_ROPE_HALF_SPLIT,
        .moe =
            {
                .hidden = 64u,
                .inter = 64u,
                .num_experts = 2u,
                .top_k = 1u,
                .group_size = 32u,
                .has_zeros = 0,
                .router_mode = BM_MOE_ROUTER_SOFTMAX_TOPK,
                .renorm = 1,
            },
    };
    layer_fixture fx;
    init_layer_fixture(dev, &d, &rng, &fx);

    // Craft V rows of W_qkv (rows [256..384)):
    //   V head 0 (rows 256..320): all-zero weights -> all-zero V group
    //   V head 1 (rows 320..384): identical tiny subnormal scale 0x0001u ->
    //     constant subnormal V vector triggering span==0 & 0x0001u scale clamp!
    uint8_t *qw = (uint8_t *)((__bridge id<MTLBuffer>)fx.w.qkv_w).contents;
    uint16_t *qs = (uint16_t *)((__bridge id<MTLBuffer>)fx.w.qkv_s).contents;
    memset(qw + 256u * 32u, 0, 64u * 32u);
    memset(qs + 256u * 2u, 0, 64u * 2u * 2u);
    memset(qw + 320u * 32u, 0x11u, 64u * 32u);
    for (uint32_t i = 0u; i < 64u * 2u; i++) {
        qs[320u * 2u + i] = 0x0001u;
    }

    bm_moe_layer_w4a16 *layer = NULL;
    CHECK_STATUS(bm_moe_layer_w4a16_create(
                     (__bridge void *)dev, (__bridge void *)q, &d, &fx.w,
                     &layer, NULL, 0),
                 BM_OK, "edge quant layer create");

    id<MTLBuffer> x = make_shared_buf(dev, 64u * 2u, nil);
    id<MTLBuffer> o = make_shared_buf(dev, 64u * 2u, nil);
    uint16_t *xp = (uint16_t *)x.contents;
    for (uint32_t i = 0u; i < 64u; i++) xp[i] = f32_to_f16(0.25f);

    id<MTLBuffer> bt = make_shared_buf(dev, 16u, nil);
    id<MTLBuffer> sl = make_shared_buf(dev, 16u, nil);
    ((uint32_t *)bt.contents)[0] = 0u;
    ((uint32_t *)sl.contents)[0] = 1u;

    const size_t toks = 1u * 2u * 16u;
    bm_llm_moe_w4a16_paged_kv_desc pd_nat = {
        .batch = 1u,
        .seq_q = 1u,
        .max_seq_kv = 16u,
        .block_size = 16u,
        .num_blocks = 1u,
        .max_blocks_per_seq = 1u,
        .kv_format = BM_SDPA_KV_NATIVE,
    };
    id<MTLBuffer> kn = make_shared_buf(dev, toks * 64u * 2u, nil);
    id<MTLBuffer> vn = make_shared_buf(dev, toks * 64u * 2u, nil);
    bm_moe_layer_w4a16_paged_kv kv_nat = {
        .k_cache = (__bridge void *)kn,
        .v_cache = (__bridge void *)vn,
        .block_tables = (__bridge void *)bt,
        .seq_lens = (__bridge void *)sl,
    };
    CHECK_STATUS(bm_moe_layer_w4a16_paged_run(
                     layer, &pd_nat, &kv_nat, (__bridge void *)x,
                     (__bridge void *)o, NULL),
                 BM_OK, "edge quant native");

    for (int fi = 0; fi < 2; fi++) {
        bm_sdpa_kv_format fmt = (fi == 0) ? BM_SDPA_KV_I8 : BM_SDPA_KV_Q4;
        for (int hz = 0; hz <= 1; hz++) {
            bm_llm_moe_w4a16_paged_kv_desc pd = pd_nat;
            pd.kv_format = fmt;
            pd.kv_group_size = 64u;
            pd.kv_has_zeros = hz;
            size_t qb = (fmt == BM_SDPA_KV_I8) ? (toks * 64u) : (toks * 32u);
            size_t sb = toks * 2u;
            size_t zb = (fmt == BM_SDPA_KV_I8) ? toks : ((toks + 1u) / 2u);
            id<MTLBuffer> kq = make_shared_buf(dev, qb, nil);
            id<MTLBuffer> vq = make_shared_buf(dev, qb, nil);
            id<MTLBuffer> ks = make_shared_buf(dev, sb, nil);
            id<MTLBuffer> vs = make_shared_buf(dev, sb, nil);
            id<MTLBuffer> kz = hz ? make_shared_buf(dev, zb, nil) : nil;
            id<MTLBuffer> vz = hz ? make_shared_buf(dev, zb, nil) : nil;
            bm_moe_layer_w4a16_paged_kv kv = {
                .k_cache = (__bridge void *)kq,
                .v_cache = (__bridge void *)vq,
                .k_scales = (__bridge void *)ks,
                .v_scales = (__bridge void *)vs,
                .k_zeros = (__bridge void *)kz,
                .v_zeros = (__bridge void *)vz,
                .block_tables = (__bridge void *)bt,
                .seq_lens = (__bridge void *)sl,
            };
            CHECK_STATUS(bm_moe_layer_w4a16_paged_run(
                             layer, &pd, &kv, (__bridge void *)x,
                             (__bridge void *)o, NULL),
                         BM_OK, "edge quant run");
            uint8_t *evq = calloc(qb, 1u);
            uint16_t *evs = calloc(toks, 2u);
            uint8_t *evz = hz ? calloc(zb, 1u) : NULL;
            if (fmt == BM_SDPA_KV_I8) {
                CHECK_STATUS(bm_sdpa_quantize_kv_i8(1u, 2u, 16u, 64u, 64u, hz,
                                                    (uint16_t *)vn.contents,
                                                    evq, evs, evz),
                             BM_OK, "edge ref i8");
            } else {
                CHECK_STATUS(bm_sdpa_quantize_kv_q4(1u, 2u, 16u, 64u, 64u, hz,
                                                    (uint16_t *)vn.contents,
                                                    evq, evs, evz),
                             BM_OK, "edge ref q4");
            }
            CHECK(memcmp(vq.contents, evq, qb) == 0 &&
                      memcmp(vs.contents, evs, sb) == 0 &&
                      (!hz || memcmp(vz.contents, evz, zb) == 0),
                  "edge quant bit-exact mismatch fmt=%d hz=%d", (int)fmt, hz);
            free(evq);
            free(evs);
            free(evz);
        }
    }
    bm_moe_layer_w4a16_free(layer);
    fx.owned = nil;
}

static void test_paged_kv_native_i8_q4_bit_exact(id<MTLDevice> dev,
                                                 id<MTLCommandQueue> q)
{
    test_paged_kv_quant_edge_branches(dev, q);
    test_paged_kv_case(dev, q, BM_SDPA_KV_NATIVE, 0u, 0, 1u, 64u, 16u,
                       0x7001ull, "paged native seq1 d64 b16");
    test_paged_kv_case(dev, q, BM_SDPA_KV_NATIVE, 0u, 0, 4u, 128u, 32u,
                       0x7002ull, "paged native seq4 d128 b32");
    test_paged_kv_case(dev, q, BM_SDPA_KV_I8, 32u, 0, 1u, 64u, 16u,
                       0x7003ull, "paged i8 sym gs32 seq1");
    test_paged_kv_case(dev, q, BM_SDPA_KV_I8, 64u, 1, 4u, 128u, 16u,
                       0x7004ull, "paged i8 aff gs64 seq4");
    test_paged_kv_case(dev, q, BM_SDPA_KV_Q4, 32u, 0, 1u, 64u, 16u,
                       0x7005ull, "paged q4 sym gs32 seq1");
    test_paged_kv_case(dev, q, BM_SDPA_KV_Q4, 64u, 1, 1u, 128u, 16u,
                       0x7006ull, "paged q4 aff gs64 ng=2 seq1");
    // Critical ng == 1 atomic 32-bit word nibble-preservation tests:
    // both decode (seq_q = 1, single odd/even nibble) and concurrent chunked
    // append (seq_q = 4, adjacent tok_idx threads racing on same 32-bit word!).
    test_paged_kv_case(dev, q, BM_SDPA_KV_Q4, 64u, 1, 1u, 64u, 16u,
                       0x7007ull, "paged q4 aff ng=1 d64 seq1");
    test_paged_kv_case(dev, q, BM_SDPA_KV_Q4, 128u, 1, 4u, 128u, 16u,
                       0x7008ull, "paged q4 aff ng=1 d128 seq4 atomic");
}

// ---------------------------------------------------------------------------
// HW Test 4: Error Paths, Private Buffer Policy & Edge Validation
// ---------------------------------------------------------------------------

static void test_error_paths_and_private_buffers(id<MTLDevice> dev,
                                                 id<MTLCommandQueue> q)
{
    rng_state rng = {.s = 0x8008ull};
    bm_llm_moe_w4a16_desc d = {
        .layer =
            {
                .hidden_dim = 128u,
                .heads_q = 4u,
                .heads_kv = 2u,
                .head_dim = 64u,
                .attn_group_size = 32u,
                .attn_has_zeros = 1,
                .has_qk_norm = 1,
                .max_seq_len = 32u,
                .eps = 1e-6f,
                .rope_theta = 1000000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .moe =
                    {
                        .hidden = 128u,
                        .inter = 128u,
                        .num_experts = 4u,
                        .top_k = 2u,
                        .group_size = 32u,
                        .has_zeros = 1,
                        .router_mode = BM_MOE_ROUTER_SOFTMAX_TOPK,
                        .renorm = 1,
                    },
            },
        .num_layers = 1u,
        .vocab_size = 64u,
        .embed_is_w4a16 = 0,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };

    llm_fixture fx;
    init_llm_fixture(dev, &d, 0, 0, &rng, &fx);

    // 1) has_qk_norm == 1 with NULL q_norm_w must fail.
    bm_moe_layer_w4a16_weights bad_lw = fx.w.layers[0];
    bad_lw.q_norm_w = NULL;
    bm_moe_layer_w4a16 *tmp_l = NULL;
    CHECK_STATUS(bm_moe_layer_w4a16_create(
                     (__bridge void *)dev, (__bridge void *)q, &d.layer,
                     &bad_lw, &tmp_l, NULL, 0),
                 BM_ERR_ARG, "qk_norm=1 null q_norm_w");

    // 2) has_qk_norm == 0 with non-NULL q_norm_w must fail.
    bm_moe_layer_w4a16_desc no_qk = d.layer;
    no_qk.has_qk_norm = 0;
    CHECK_STATUS(bm_moe_layer_w4a16_create(
                     (__bridge void *)dev, (__bridge void *)q, &no_qk,
                     &fx.w.layers[0], &tmp_l, NULL, 0),
                 BM_ERR_ARG, "qk_norm=0 non-null q_norm_w");

    // 3) Private weight buffer: accepted by GPU, rejected by HETERO!
    id<MTLBuffer> priv_na =
        [dev newBufferWithLength:128u * 2u
                         options:MTLResourceStorageModePrivate];
    id<MTLCommandBuffer> bcb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [bcb blitCommandEncoder];
    [blit copyFromBuffer:(__bridge id<MTLBuffer>)fx.w.layers[0].norm_attn_w
            sourceOffset:0
                toBuffer:priv_na
       destinationOffset:0
                    size:128u * 2u];
    [blit endEncoding];
    [bcb commit];
    [bcb waitUntilCompleted];

    bm_moe_layer_w4a16_weights priv_lw = fx.w.layers[0];
    priv_lw.norm_attn_w = (__bridge void *)priv_na;
    bm_moe_layer_w4a16 *priv_layer = NULL;
    CHECK_STATUS(bm_moe_layer_w4a16_create(
                     (__bridge void *)dev, (__bridge void *)q, &d.layer,
                     &priv_lw, &priv_layer, NULL, 0),
                 BM_OK, "private weight layer create");

    size_t kv_bytes = (size_t)2u * 32u * 64u * 2u;
    id<MTLBuffer> x_sh = make_shared_buf(dev, 128u * 2u, nil);
    id<MTLBuffer> o_sh = make_shared_buf(dev, 128u * 2u, nil);
    id<MTLBuffer> k_sh = make_shared_buf(dev, kv_bytes, nil);
    id<MTLBuffer> v_sh = make_shared_buf(dev, kv_bytes, nil);
    id<MTLBuffer> k_priv =
        [dev newBufferWithLength:kv_bytes
                         options:MTLResourceStorageModePrivate];
    id<MTLBuffer> small = make_shared_buf(dev, 16u, nil);

    CHECK_STATUS(bm_moe_layer_w4a16_run(
                     priv_layer, (__bridge void *)x_sh, (__bridge void *)k_priv,
                     (__bridge void *)v_sh, (__bridge void *)o_sh, 1u, 0u,
                     BM_LLM_MOE_GPU, NULL),
                 BM_OK, "private weights+kv accepted in GPU");
    CHECK_STATUS(bm_moe_layer_w4a16_run(
                     priv_layer, (__bridge void *)x_sh, (__bridge void *)k_sh,
                     (__bridge void *)v_sh, (__bridge void *)o_sh, 1u, 0u,
                     BM_LLM_MOE_HETERO, NULL),
                 BM_ERR_ARG, "private weights rejected in HETERO");
    bm_moe_layer_w4a16_free(priv_layer);

    // Shared-weight LLM: test private KV/logits rejection in HETERO,
    // out-of-range token IDs -> BM_ERR_RANGE, undersized buffers -> BM_ERR_ARG.
    bm_llm_moe_w4a16 *llm = NULL;
    CHECK_STATUS(bm_llm_moe_w4a16_create(
                     (__bridge void *)dev, (__bridge void *)q, &d, &fx.w, &llm,
                     NULL, 0),
                 BM_OK, "error test llm create");
    id<MTLBuffer> log_sh = make_shared_buf(dev, 64u * 2u, nil);
    id<MTLBuffer> log_priv =
        [dev newBufferWithLength:64u * 2u
                         options:MTLResourceStorageModePrivate];
    void *ka_sh[1] = {(__bridge void *)k_sh};
    void *va_sh[1] = {(__bridge void *)v_sh};
    void *ka_pr[1] = {(__bridge void *)k_priv};
    bm_llm_moe_w4a16_kv_cache kv_sh = {.k = ka_sh, .v = va_sh};
    bm_llm_moe_w4a16_kv_cache kv_pr = {.k = ka_pr, .v = va_sh};
    uint32_t good_tok = 3u;
    uint32_t bad_tok = 64u; // == vocab_size -> BM_ERR_RANGE
    uint32_t am = 0u;

    CHECK_STATUS(bm_llm_moe_w4a16_forward(llm, &kv_sh, &bad_tok, 1u, 0u, 1,
                                          (__bridge void *)log_sh, &am,
                                          BM_LLM_MOE_GPU, NULL),
                 BM_ERR_RANGE, "out-of-range token");
    CHECK_STATUS(bm_llm_moe_w4a16_forward(llm, &kv_sh, &good_tok, 1u, 32u, 1,
                                          (__bridge void *)log_sh, &am,
                                          BM_LLM_MOE_GPU, NULL),
                 BM_ERR_ARG, "pos_offset out of range");
    CHECK_STATUS(bm_llm_moe_w4a16_forward(llm, &kv_sh, &good_tok, 1u, 0u, 1,
                                          (__bridge void *)small, &am,
                                          BM_LLM_MOE_GPU, NULL),
                 BM_ERR_ARG, "undersized logits");
    CHECK_STATUS(bm_llm_moe_w4a16_forward(llm, &kv_pr, &good_tok, 1u, 0u, 1,
                                          (__bridge void *)log_priv, &am,
                                          BM_LLM_MOE_GPU, NULL),
                 BM_OK, "private kv+logits accepted in LLM GPU");
    CHECK_STATUS(bm_llm_moe_w4a16_forward(llm, &kv_pr, &good_tok, 1u, 0u, 1,
                                          (__bridge void *)log_sh, &am,
                                          BM_LLM_MOE_HETERO, NULL),
                 BM_ERR_ARG, "private kv rejected in LLM HETERO");
    CHECK_STATUS(bm_llm_moe_w4a16_forward(llm, &kv_sh, &good_tok, 1u, 0u, 1,
                                          (__bridge void *)log_priv, &am,
                                          BM_LLM_MOE_HETERO, NULL),
                 BM_ERR_ARG, "private logits rejected in LLM HETERO");

    bm_llm_moe_w4a16_free(llm);
    free_llm_fixture(&fx);
}

// ---------------------------------------------------------------------------
// HW Test 5: Full End-to-End 2-Layer Qwen3 MPSGraph Parity
// ---------------------------------------------------------------------------

static MPSGraphTensor *mps_w4a16_linear(MPSGraph *g, MPSGraphTensor *x,
                                        MPSGraphTensor *w_u4,
                                        MPSGraphTensor *s_f16,
                                        MPSGraphTensor *z_u4, uint32_t out_n,
                                        uint32_t in_k, uint32_t gs)
{
    // macOS 27.2 MPSGraph quirk: dequantize UInt4 -> Float16 (not Float32 with
    // Float16 scale, which outputs zeros!), then cast to Float32 for matmul.
    MPSGraphTensor *w_f16 =
        [g dequantizeTensor:w_u4
                scaleTensor:s_f16
            zeroPointTensor:z_u4
                   dataType:MPSDataTypeFloat16
                       name:nil];
    MPSGraphTensor *w_t = [g transposeTensor:w_f16 dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *xf = [g castTensor:x toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *wf = [g castTensor:w_t toType:MPSDataTypeFloat32 name:nil];
    (void)out_n;
    (void)in_k;
    (void)gs;
    MPSGraphTensor *y = [g matrixMultiplicationWithPrimaryTensor:xf
                                                 secondaryTensor:wf
                                                            name:nil];
    return [g castTensor:y toType:MPSDataTypeFloat16 name:nil];
}

static MPSGraphTensor *mps_rmsnorm(MPSGraph *g, MPSGraphTensor *x,
                                   MPSGraphTensor *w, float eps)
{
    MPSGraphTensor *xf = [g castTensor:x toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *wf = [g castTensor:w toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *sq = [g multiplicationWithPrimaryTensor:xf
                                            secondaryTensor:xf
                                                       name:nil];
    MPSGraphTensor *mn = [g meanOfTensor:sq axes:@[ @(-1) ] name:nil];
    MPSGraphTensor *ec = [g constantWithScalar:eps dataType:MPSDataTypeFloat32];
    MPSGraphTensor *inv =
        [g reciprocalSquareRootWithTensor:[g additionWithPrimaryTensor:mn
                                                       secondaryTensor:ec
                                                                  name:nil]
                                     name:nil];
    MPSGraphTensor *yn =
        [g multiplicationWithPrimaryTensor:
               [g multiplicationWithPrimaryTensor:xf secondaryTensor:inv name:nil]
                           secondaryTensor:wf
                                      name:nil];
    return [g castTensor:yn toType:MPSDataTypeFloat16 name:nil];
}

static void test_mpsgraph_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    // 2-layer Qwen3-style (H=128, q_dim=256 != H, has_qk_norm=1, E=4, top_k=2,
    // SOFTMAX_TOPK + renorm, W4A16 affine weights) vs MPSGraph full-model graph.
    rng_state rng = {.s = 0x9009ull};
    bm_llm_moe_w4a16_desc d = {
        .layer =
            {
                .hidden_dim = 128u,
                .heads_q = 4u,
                .heads_kv = 2u,
                .head_dim = 64u,
                .attn_group_size = 32u,
                .attn_has_zeros = 1,
                .has_qk_norm = 1,
                .max_seq_len = 32u,
                .eps = 1e-6f,
                .rope_theta = 1000000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .moe =
                    {
                        .hidden = 128u,
                        .inter = 128u,
                        .num_experts = 4u,
                        .top_k = 2u,
                        .group_size = 32u,
                        .has_zeros = 1,
                        .router_mode = BM_MOE_ROUTER_SOFTMAX_TOPK,
                        .renorm = 1,
                    },
            },
        .num_layers = 2u,
        .vocab_size = 96u,
        .embed_is_w4a16 = 0,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };

    llm_fixture fx;
    init_llm_fixture(dev, &d, 0, 0, &rng, &fx);

    bm_llm_moe_w4a16 *llm = NULL;
    CHECK_STATUS(bm_llm_moe_w4a16_create(
                     (__bridge void *)dev, (__bridge void *)q, &d, &fx.w, &llm,
                     NULL, 0),
                 BM_OK, "mpsgraph llm create");

    const uint32_t S = 4u;
    const uint32_t H = 128u, Hq = 4u, Hkv = 2u, D = 64u, q_dim = 256u;
    const uint32_t n_qkv = 512u, E = 4u, Inter = 128u, V = 96u, gs = 32u;
    uint32_t tokens[4] = {3u, 19u, 42u, 77u};

    size_t kv_bytes = (size_t)Hkv * 32u * D * 2u;
    id<MTLBuffer> k0 = make_shared_buf(dev, kv_bytes, nil);
    id<MTLBuffer> v0 = make_shared_buf(dev, kv_bytes, nil);
    id<MTLBuffer> k1 = make_shared_buf(dev, kv_bytes, nil);
    id<MTLBuffer> v1 = make_shared_buf(dev, kv_bytes, nil);
    void *ka[2] = {(__bridge void *)k0, (__bridge void *)k1};
    void *va[2] = {(__bridge void *)v0, (__bridge void *)v1};
    bm_llm_moe_w4a16_kv_cache kv = {.k = ka, .v = va};
    id<MTLBuffer> our_logits = make_shared_buf(dev, (size_t)S * V * 2u, nil);
    uint32_t our_am = 0u;
    CHECK_STATUS(bm_llm_moe_w4a16_forward(llm, &kv, tokens, S, 0u, 0,
                                          (__bridge void *)our_logits, &our_am,
                                          BM_LLM_MOE_GPU, NULL),
                 BM_OK, "mpsgraph our run");

    // Build exact MPSGraph for the 2-layer Qwen3 MoE LLM.
    MPSGraph *g = [MPSGraph new];
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds =
        [NSMutableDictionary new];

    // Precompute cos/sin [S, D/2] in float32 for positions 0..S-1.
    id<MTLBuffer> cos_b = make_shared_buf(dev, (size_t)S * (D / 2u) * 4u, nil);
    id<MTLBuffer> sin_b = make_shared_buf(dev, (size_t)S * (D / 2u) * 4u, nil);
    float *cp = (float *)cos_b.contents;
    float *sp = (float *)sin_b.contents;
    for (uint32_t s = 0u; s < S; s++) {
        for (uint32_t j = 0u; j < D / 2u; j++) {
            double ang = (double)s * pow(1000000.0, -2.0 * (double)j / (double)D);
            cp[s * (D / 2u) + j] = (float)cos(ang);
            sp[s * (D / 2u) + j] = (float)sin(ang);
        }
    }
    MPSGraphTensor *cos_t = [g placeholderWithShape:@[ @1, @(S), @(D / 2u) ]
                                           dataType:MPSDataTypeFloat32
                                               name:@"cos"];
    MPSGraphTensor *sin_t = [g placeholderWithShape:@[ @1, @(S), @(D / 2u) ]
                                           dataType:MPSDataTypeFloat32
                                               name:@"sin"];
    feeds[cos_t] = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:cos_b
                    shape:@[ @1, @(S), @(D / 2u) ]
                 dataType:MPSDataTypeFloat32];
    feeds[sin_t] = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:sin_b
                    shape:@[ @1, @(S), @(D / 2u) ]
                 dataType:MPSDataTypeFloat32];

    // Embedding lookup.
    id<MTLBuffer> tok_b = make_shared_buf(dev, (size_t)S * 4u, nil);
    memcpy(tok_b.contents, tokens, (size_t)S * 4u);
    MPSGraphTensor *tok_t = [g placeholderWithShape:@[ @(S) ]
                                           dataType:MPSDataTypeUInt32
                                               name:@"tok"];
    MPSGraphTensor *emb_t = [g placeholderWithShape:@[ @(V), @(H) ]
                                           dataType:MPSDataTypeFloat16
                                               name:@"emb"];
    feeds[tok_t] = [[MPSGraphTensorData alloc] initWithMTLBuffer:tok_b
                                                           shape:@[ @(S) ]
                                                        dataType:MPSDataTypeUInt32];
    feeds[emb_t] = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:(__bridge id<MTLBuffer>)fx.w.embed_w
                    shape:@[ @(V), @(H) ]
                 dataType:MPSDataTypeFloat16];
    MPSGraphTensor *h_cur = [g gatherWithUpdatesTensor:emb_t
                                         indicesTensor:tok_t
                                                  axis:0
                                       batchDimensions:0
                                                  name:nil];

    // Causal mask [1, 1, S, S] in Float16 (required by MPSGraph SDPA).
    id<MTLBuffer> mask_b = make_shared_buf(dev, (size_t)S * S * 2u, nil);
    uint16_t *mp = (uint16_t *)mask_b.contents;
    for (uint32_t r = 0u; r < S; r++) {
        for (uint32_t c = 0u; c < S; c++) {
            mp[r * S + c] = (c <= r) ? f32_to_f16(0.0f) : f32_to_f16(-INFINITY);
        }
    }
    MPSGraphTensor *mask_t = [g placeholderWithShape:@[ @1, @1, @(S), @(S) ]
                                            dataType:MPSDataTypeFloat16
                                                name:@"mask"];
    feeds[mask_t] = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:mask_b
                    shape:@[ @1, @1, @(S), @(S) ]
                 dataType:MPSDataTypeFloat16];

    for (uint32_t l = 0u; l < 2u; l++) {
        const bm_moe_layer_w4a16_weights *lw = &fx.w.layers[l];
        MPSGraphTensor *na = [g placeholderWithShape:@[ @(H) ]
                                            dataType:MPSDataTypeFloat16
                                                name:nil];
        MPSGraphTensor *nf = [g placeholderWithShape:@[ @(H) ]
                                            dataType:MPSDataTypeFloat16
                                                name:nil];
        MPSGraphTensor *qn = [g placeholderWithShape:@[ @(D) ]
                                            dataType:MPSDataTypeFloat16
                                                name:nil];
        MPSGraphTensor *kn = [g placeholderWithShape:@[ @(D) ]
                                            dataType:MPSDataTypeFloat16
                                                name:nil];
        feeds[na] = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:(__bridge id<MTLBuffer>)lw->norm_attn_w
                        shape:@[ @(H) ]
                     dataType:MPSDataTypeFloat16];
        feeds[nf] = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:(__bridge id<MTLBuffer>)lw->norm_ffn_w
                        shape:@[ @(H) ]
                     dataType:MPSDataTypeFloat16];
        feeds[qn] = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:(__bridge id<MTLBuffer>)lw->q_norm_w
                        shape:@[ @(D) ]
                     dataType:MPSDataTypeFloat16];
        feeds[kn] = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:(__bridge id<MTLBuffer>)lw->k_norm_w
                        shape:@[ @(D) ]
                     dataType:MPSDataTypeFloat16];

        MPSGraphTensor *xn = mps_rmsnorm(g, h_cur, na, d.layer.eps);

        MPSGraphTensor *qkv_w = [g placeholderWithShape:@[ @(n_qkv), @(H) ]
                                               dataType:MPSDataTypeUInt4
                                                   name:nil];
        MPSGraphTensor *qkv_s =
            [g placeholderWithShape:@[ @(n_qkv), @(H / gs) ]
                           dataType:MPSDataTypeFloat16
                               name:nil];
        MPSGraphTensor *qkv_z =
            [g placeholderWithShape:@[ @(n_qkv), @(H / gs) ]
                           dataType:MPSDataTypeUInt4
                               name:nil];
        feeds[qkv_w] = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:(__bridge id<MTLBuffer>)lw->qkv_w
                        shape:@[ @(n_qkv), @(H) ]
                     dataType:MPSDataTypeUInt4];
        feeds[qkv_s] = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:(__bridge id<MTLBuffer>)lw->qkv_s
                        shape:@[ @(n_qkv), @(H / gs) ]
                     dataType:MPSDataTypeFloat16];
        feeds[qkv_z] = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:(__bridge id<MTLBuffer>)lw->qkv_z
                        shape:@[ @(n_qkv), @(H / gs) ]
                     dataType:MPSDataTypeUInt4];
        MPSGraphTensor *qkv =
            mps_w4a16_linear(g, xn, qkv_w, qkv_s, qkv_z, n_qkv, H, gs);

        MPSGraphTensor *q_s = [g sliceTensor:qkv
                                   dimension:1
                                       start:0
                                      length:q_dim
                                        name:nil];
        MPSGraphTensor *k_s = [g sliceTensor:qkv
                                   dimension:1
                                       start:q_dim
                                      length:Hkv * D
                                        name:nil];
        MPSGraphTensor *v_s = [g sliceTensor:qkv
                                   dimension:1
                                       start:q_dim + Hkv * D
                                      length:Hkv * D
                                        name:nil];

        MPSGraphTensor *qh = [g transposeTensor:[g reshapeTensor:q_s
                                                       withShape:@[ @(S), @(Hq), @(D) ]
                                                            name:nil]
                                      dimension:0
                                  withDimension:1
                                           name:nil];
        MPSGraphTensor *kh = [g transposeTensor:[g reshapeTensor:k_s
                                                       withShape:@[ @(S), @(Hkv), @(D) ]
                                                            name:nil]
                                      dimension:0
                                  withDimension:1
                                           name:nil];
        MPSGraphTensor *vh = [g transposeTensor:[g reshapeTensor:v_s
                                                       withShape:@[ @(S), @(Hkv), @(D) ]
                                                            name:nil]
                                      dimension:0
                                  withDimension:1
                                           name:nil];

        // Per-head QK-RMSNorm + Half-Split RoPE.
        qh = mps_rmsnorm(g, qh, qn, d.layer.eps);
        kh = mps_rmsnorm(g, kh, kn, d.layer.eps);

        MPSGraphTensor *q0 = [g castTensor:[g sliceTensor:qh dimension:2 start:0 length:D / 2u name:nil]
                                    toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *q1 = [g castTensor:[g sliceTensor:qh dimension:2 start:D / 2u length:D / 2u name:nil]
                                    toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *qr0 = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:q0 secondaryTensor:cos_t name:nil]
                                              secondaryTensor:[g multiplicationWithPrimaryTensor:q1 secondaryTensor:sin_t name:nil]
                                                         name:nil];
        MPSGraphTensor *qr1 = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:q1 secondaryTensor:cos_t name:nil]
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:q0 secondaryTensor:sin_t name:nil]
                                                      name:nil];
        qh = [g castTensor:[g concatTensors:@[ qr0, qr1 ] dimension:2 name:nil]
                    toType:MPSDataTypeFloat16 name:nil];

        MPSGraphTensor *k0t = [g castTensor:[g sliceTensor:kh dimension:2 start:0 length:D / 2u name:nil]
                                     toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *k1t = [g castTensor:[g sliceTensor:kh dimension:2 start:D / 2u length:D / 2u name:nil]
                                     toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *kr0 = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:k0t secondaryTensor:cos_t name:nil]
                                              secondaryTensor:[g multiplicationWithPrimaryTensor:k1t secondaryTensor:sin_t name:nil]
                                                         name:nil];
        MPSGraphTensor *kr1 = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:k1t secondaryTensor:cos_t name:nil]
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:k0t secondaryTensor:sin_t name:nil]
                                                      name:nil];
        kh = [g castTensor:[g concatTensors:@[ kr0, kr1 ] dimension:2 name:nil]
                    toType:MPSDataTypeFloat16 name:nil];

        MPSGraphTensor *q4 = [g reshapeTensor:qh withShape:@[ @1, @(Hq), @(S), @(D) ] name:nil];
        MPSGraphTensor *k4 = [g reshapeTensor:kh withShape:@[ @1, @(Hkv), @(S), @(D) ] name:nil];
        MPSGraphTensor *v4 = [g reshapeTensor:vh withShape:@[ @1, @(Hkv), @(S), @(D) ] name:nil];
        MPSGraphTensor *sdpa =
            [g scaledDotProductAttentionWithQueryTensor:q4
                                              keyTensor:k4
                                            valueTensor:v4
                                             maskTensor:mask_t
                                                  scale:(1.0f / sqrtf((float)D))
                                                   name:nil];
        MPSGraphTensor *a_flat = [g
            reshapeTensor:[g transposeTensor:[g reshapeTensor:sdpa
                                                    withShape:@[ @(Hq), @(S), @(D) ]
                                                         name:nil]
                                   dimension:0
                               withDimension:1
                                        name:nil]
                withShape:@[ @(S), @(q_dim) ]
                     name:nil];

        MPSGraphTensor *o_w = [g placeholderWithShape:@[ @(H), @(q_dim) ]
                                             dataType:MPSDataTypeUInt4
                                                 name:nil];
        MPSGraphTensor *o_s =
            [g placeholderWithShape:@[ @(H), @(q_dim / gs) ]
                           dataType:MPSDataTypeFloat16
                               name:nil];
        MPSGraphTensor *o_z =
            [g placeholderWithShape:@[ @(H), @(q_dim / gs) ]
                           dataType:MPSDataTypeUInt4
                               name:nil];
        feeds[o_w] = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:(__bridge id<MTLBuffer>)lw->o_w
                        shape:@[ @(H), @(q_dim) ]
                     dataType:MPSDataTypeUInt4];
        feeds[o_s] = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:(__bridge id<MTLBuffer>)lw->o_s
                        shape:@[ @(H), @(q_dim / gs) ]
                     dataType:MPSDataTypeFloat16];
        feeds[o_z] = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:(__bridge id<MTLBuffer>)lw->o_z
                        shape:@[ @(H), @(q_dim / gs) ]
                     dataType:MPSDataTypeUInt4];
        MPSGraphTensor *o_out =
            mps_w4a16_linear(g, a_flat, o_w, o_s, o_z, H, q_dim, gs);

        MPSGraphTensor *res_mid =
            [g castTensor:[g additionWithPrimaryTensor:
                                 [g castTensor:h_cur toType:MPSDataTypeFloat32 name:nil]
                                       secondaryTensor:
                                 [g castTensor:o_out toType:MPSDataTypeFloat32 name:nil]
                                                  name:nil]
                   toType:MPSDataTypeFloat16
                     name:nil];

        MPSGraphTensor *xn2 = mps_rmsnorm(g, res_mid, nf, d.layer.eps);

        // Full MoE FFN in MPSGraph (softmax -> topk -> renorm -> expert SwiGLU).
        MPSGraphTensor *wr = [g placeholderWithShape:@[ @(E), @(H) ]
                                            dataType:MPSDataTypeFloat16
                                                name:nil];
        feeds[wr] = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:(__bridge id<MTLBuffer>)lw->moe.w_router
                        shape:@[ @(E), @(H) ]
                     dataType:MPSDataTypeFloat16];
        MPSGraphTensor *r_log =
            [g matrixMultiplicationWithPrimaryTensor:
                   [g castTensor:xn2 toType:MPSDataTypeFloat32 name:nil]
                                     secondaryTensor:
                   [g transposeTensor:[g castTensor:wr toType:MPSDataTypeFloat32 name:nil]
                            dimension:0
                        withDimension:1
                                 name:nil]
                                                name:nil];
        MPSGraphTensor *r_prob = [g softMaxWithTensor:r_log axis:-1 name:nil];
        NSArray<MPSGraphTensor *> *tk = [g topKWithSourceTensor:r_prob axis:-1 k:2 name:nil];
        MPSGraphTensor *tk_v = tk[0];
        MPSGraphTensor *tk_i = tk[1];
        MPSGraphTensor *tk_sum = [g reductionSumWithTensor:tk_v axis:-1 name:nil];
        MPSGraphTensor *tk_w = [g divisionWithPrimaryTensor:tk_v secondaryTensor:tk_sum name:nil];

        // Dense all-experts pass weighted by scatter of top-k weights.
        MPSGraphTensor *wg = [g placeholderWithShape:@[ @(E), @(Inter), @(H) ]
                                            dataType:MPSDataTypeUInt4
                                                name:nil];
        MPSGraphTensor *sg = [g placeholderWithShape:@[ @(E), @(Inter), @(H / gs) ]
                                            dataType:MPSDataTypeFloat16
                                                name:nil];
        MPSGraphTensor *zg = [g placeholderWithShape:@[ @(E), @(Inter), @(H / gs) ]
                                            dataType:MPSDataTypeUInt4
                                                name:nil];
        MPSGraphTensor *wu = [g placeholderWithShape:@[ @(E), @(Inter), @(H) ]
                                            dataType:MPSDataTypeUInt4
                                                name:nil];
        MPSGraphTensor *su = [g placeholderWithShape:@[ @(E), @(Inter), @(H / gs) ]
                                            dataType:MPSDataTypeFloat16
                                                name:nil];
        MPSGraphTensor *zu = [g placeholderWithShape:@[ @(E), @(Inter), @(H / gs) ]
                                            dataType:MPSDataTypeUInt4
                                                name:nil];
        MPSGraphTensor *wd = [g placeholderWithShape:@[ @(E), @(H), @(Inter) ]
                                            dataType:MPSDataTypeUInt4
                                                name:nil];
        MPSGraphTensor *sd = [g placeholderWithShape:@[ @(E), @(H), @(Inter / gs) ]
                                            dataType:MPSDataTypeFloat16
                                                name:nil];
        MPSGraphTensor *zd = [g placeholderWithShape:@[ @(E), @(H), @(Inter / gs) ]
                                            dataType:MPSDataTypeUInt4
                                                name:nil];
        feeds[wg] = [[MPSGraphTensorData alloc] initWithMTLBuffer:(__bridge id<MTLBuffer>)lw->moe.w_gate shape:@[ @(E), @(Inter), @(H) ] dataType:MPSDataTypeUInt4];
        feeds[sg] = [[MPSGraphTensorData alloc] initWithMTLBuffer:(__bridge id<MTLBuffer>)lw->moe.s_gate shape:@[ @(E), @(Inter), @(H / gs) ] dataType:MPSDataTypeFloat16];
        feeds[zg] = [[MPSGraphTensorData alloc] initWithMTLBuffer:(__bridge id<MTLBuffer>)lw->moe.z_gate shape:@[ @(E), @(Inter), @(H / gs) ] dataType:MPSDataTypeUInt4];
        feeds[wu] = [[MPSGraphTensorData alloc] initWithMTLBuffer:(__bridge id<MTLBuffer>)lw->moe.w_up shape:@[ @(E), @(Inter), @(H) ] dataType:MPSDataTypeUInt4];
        feeds[su] = [[MPSGraphTensorData alloc] initWithMTLBuffer:(__bridge id<MTLBuffer>)lw->moe.s_up shape:@[ @(E), @(Inter), @(H / gs) ] dataType:MPSDataTypeFloat16];
        feeds[zu] = [[MPSGraphTensorData alloc] initWithMTLBuffer:(__bridge id<MTLBuffer>)lw->moe.z_up shape:@[ @(E), @(Inter), @(H / gs) ] dataType:MPSDataTypeUInt4];
        feeds[wd] = [[MPSGraphTensorData alloc] initWithMTLBuffer:(__bridge id<MTLBuffer>)lw->moe.w_down shape:@[ @(E), @(H), @(Inter) ] dataType:MPSDataTypeUInt4];
        feeds[sd] = [[MPSGraphTensorData alloc] initWithMTLBuffer:(__bridge id<MTLBuffer>)lw->moe.s_down shape:@[ @(E), @(H), @(Inter / gs) ] dataType:MPSDataTypeFloat16];
        feeds[zd] = [[MPSGraphTensorData alloc] initWithMTLBuffer:(__bridge id<MTLBuffer>)lw->moe.z_down shape:@[ @(E), @(H), @(Inter / gs) ] dataType:MPSDataTypeUInt4];

        MPSGraphTensor *wg_f = [g castTensor:[g dequantizeTensor:wg scaleTensor:sg zeroPointTensor:zg dataType:MPSDataTypeFloat16 name:nil] toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *wu_f = [g castTensor:[g dequantizeTensor:wu scaleTensor:su zeroPointTensor:zu dataType:MPSDataTypeFloat16 name:nil] toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *wd_f = [g castTensor:[g dequantizeTensor:wd scaleTensor:sd zeroPointTensor:zd dataType:MPSDataTypeFloat16 name:nil] toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *xb = [g broadcastTensor:[g reshapeTensor:[g castTensor:xn2 toType:MPSDataTypeFloat32 name:nil]
                                                       withShape:@[ @1, @(S), @(H) ] name:nil]
                                        toShape:@[ @(E), @(S), @(H) ] name:nil];
        MPSGraphTensor *go = [g matrixMultiplicationWithPrimaryTensor:xb
                                                      secondaryTensor:[g transposeTensor:wg_f dimension:1 withDimension:2 name:nil] name:nil];
        MPSGraphTensor *uo = [g matrixMultiplicationWithPrimaryTensor:xb
                                                      secondaryTensor:[g transposeTensor:wu_f dimension:1 withDimension:2 name:nil] name:nil];
        MPSGraphTensor *act = [g multiplicationWithPrimaryTensor:
                                     [g multiplicationWithPrimaryTensor:go secondaryTensor:[g sigmoidWithTensor:go name:nil] name:nil]
                                                 secondaryTensor:uo name:nil];
        MPSGraphTensor *eo = [g matrixMultiplicationWithPrimaryTensor:act
                                                      secondaryTensor:[g transposeTensor:wd_f dimension:1 withDimension:2 name:nil] name:nil];
        // [S, E, H]
        MPSGraphTensor *eo_seh = [g transposeTensor:eo dimension:0 withDimension:1 name:nil];
        MPSGraphTensor *sel = [g gatherWithUpdatesTensor:eo_seh indicesTensor:tk_i axis:1 batchDimensions:1 name:nil];
        MPSGraphTensor *w3 = [g reshapeTensor:tk_w withShape:@[ @(S), @2, @1 ] name:nil];
        MPSGraphTensor *moe_out =
            [g reshapeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:sel secondaryTensor:w3 name:nil] axis:1 name:nil]
                   withShape:@[ @(S), @(H) ] name:nil];
        h_cur = [g castTensor:[g additionWithPrimaryTensor:[g castTensor:res_mid toType:MPSDataTypeFloat32 name:nil]
                                           secondaryTensor:moe_out name:nil]
                       toType:MPSDataTypeFloat16 name:nil];
    }

    // Final norm + LM head.
    MPSGraphTensor *nfw = [g placeholderWithShape:@[ @(H) ] dataType:MPSDataTypeFloat16 name:nil];
    feeds[nfw] = [[MPSGraphTensorData alloc] initWithMTLBuffer:(__bridge id<MTLBuffer>)fx.w.norm_final_w shape:@[ @(H) ] dataType:MPSDataTypeFloat16];
    MPSGraphTensor *hf = mps_rmsnorm(g, h_cur, nfw, d.layer.eps);
    MPSGraphTensor *lmw = [g placeholderWithShape:@[ @(V), @(H) ] dataType:MPSDataTypeUInt4 name:nil];
    MPSGraphTensor *lms = [g placeholderWithShape:@[ @(V), @(H / gs) ] dataType:MPSDataTypeFloat16 name:nil];
    MPSGraphTensor *lmz = [g placeholderWithShape:@[ @(V), @(H / gs) ] dataType:MPSDataTypeUInt4 name:nil];
    feeds[lmw] = [[MPSGraphTensorData alloc] initWithMTLBuffer:(__bridge id<MTLBuffer>)fx.w.lm_head_w shape:@[ @(V), @(H) ] dataType:MPSDataTypeUInt4];
    feeds[lms] = [[MPSGraphTensorData alloc] initWithMTLBuffer:(__bridge id<MTLBuffer>)fx.w.lm_head_s shape:@[ @(V), @(H / gs) ] dataType:MPSDataTypeFloat16];
    feeds[lmz] = [[MPSGraphTensorData alloc] initWithMTLBuffer:(__bridge id<MTLBuffer>)fx.w.lm_head_z shape:@[ @(V), @(H / gs) ] dataType:MPSDataTypeUInt4];
    MPSGraphTensor *mps_log = mps_w4a16_linear(g, hf, lmw, lms, lmz, V, H, gs);

    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res =
        [g runWithMTLCommandQueue:q
                            feeds:feeds
                    targetTensors:@[ mps_log ]
                 targetOperations:nil];
    uint16_t *mps_bits = malloc((size_t)S * V * 2u);
    [res[mps_log].mpsndarray readBytes:mps_bits strideBytes:NULL];

    double *mps_ref = malloc((size_t)S * V * sizeof(double));
    for (size_t i = 0u; i < (size_t)S * V; i++) {
        mps_ref[i] = (double)f16_to_f32(mps_bits[i]);
    }
    check_f16_arr((uint16_t *)our_logits.contents, mps_ref, (size_t)S * V, 3e-2,
                  3e-2, "2L qwen3 vs MPSGraph");
    uint32_t mps_am = ref_argmax_row(mps_ref + (size_t)(S - 1u) * V, V);
    CHECK(our_am == mps_am, "MPSGraph parity argmax: ours=%u mps=%u", our_am,
          mps_am);

    free(mps_bits);
    free(mps_ref);
    bm_llm_moe_w4a16_free(llm);
    free_llm_fixture(&fx);
}

// ---------------------------------------------------------------------------
// HW Test 6: 4-Caller Shared-Handle Concurrent TSan Stress
// ---------------------------------------------------------------------------

typedef struct tsan_worker_arg {
    bm_llm_moe_w4a16 *llm;
    const bm_llm_moe_w4a16_desc *desc;
    const bm_llm_moe_w4a16_paged_kv_desc *pd;
    id<MTLDevice> dev;
    uint32_t tid;
    uint32_t token_id;
    uint32_t expected_am_strided;
    uint32_t expected_am_paged;
    int ok;
} tsan_worker_arg;

static void *tsan_worker(void *p)
{
    @autoreleasepool {
        tsan_worker_arg *a = (tsan_worker_arg *)p;
        const uint32_t L = a->desc->num_layers;
        const uint32_t Hkv = a->desc->layer.heads_kv;
        const uint32_t D = a->desc->layer.head_dim;
        const size_t kv_b = (size_t)Hkv * a->desc->layer.max_seq_len * D * 2u;

        id<MTLBuffer> k0 = make_shared_buf(a->dev, kv_b, nil);
        id<MTLBuffer> v0 = make_shared_buf(a->dev, kv_b, nil);
        id<MTLBuffer> k1 = make_shared_buf(a->dev, kv_b, nil);
        id<MTLBuffer> v1 = make_shared_buf(a->dev, kv_b, nil);
        void *ka[2] = {(__bridge void *)k0, (__bridge void *)k1};
        void *va[2] = {(__bridge void *)v0, (__bridge void *)v1};
        bm_llm_moe_w4a16_kv_cache kv = {.k = ka, .v = va};

        const size_t toks = (size_t)a->pd->num_blocks * Hkv * a->pd->block_size;
        const uint32_t ng = D / a->pd->kv_group_size;
        id<MTLBuffer> pk[2], pv[2], pks[2], pvs[2], pkz[2], pvz[2];
        void *pka[2], *pva[2], *pksa[2], *pvsa[2], *pkza[2], *pvza[2];
        for (uint32_t l = 0u; l < L; l++) {
            pk[l] = make_shared_buf(a->dev, toks * (D / 2u), nil);
            pv[l] = make_shared_buf(a->dev, toks * (D / 2u), nil);
            pks[l] = make_shared_buf(a->dev, toks * ng * 2u, nil);
            pvs[l] = make_shared_buf(a->dev, toks * ng * 2u, nil);
            pkz[l] = make_shared_buf(a->dev, (toks * ng + 1u) / 2u, nil);
            pvz[l] = make_shared_buf(a->dev, (toks * ng + 1u) / 2u, nil);
            pka[l] = (__bridge void *)pk[l];
            pva[l] = (__bridge void *)pv[l];
            pksa[l] = (__bridge void *)pks[l];
            pvsa[l] = (__bridge void *)pvs[l];
            pkza[l] = (__bridge void *)pkz[l];
            pvza[l] = (__bridge void *)pvz[l];
        }
        id<MTLBuffer> bt = make_shared_buf(a->dev, 16u, nil);
        id<MTLBuffer> sl = make_shared_buf(a->dev, 16u, nil);
        ((uint32_t *)bt.contents)[0] = 0u;
        ((uint32_t *)sl.contents)[0] = 1u;
        bm_llm_moe_w4a16_paged_kv_cache pkv = {
            .k_cache = pka,
            .v_cache = pva,
            .k_scales = pksa,
            .v_scales = pvsa,
            .k_zeros = pkza,
            .v_zeros = pvza,
            .block_tables = (__bridge void *)bt,
            .seq_lens = (__bridge void *)sl,
        };

        a->ok = 1;
        for (int it = 0; it < 6; it++) {
            uint32_t am_s = 0u, am_p = 0u;
            bm_status s1 = bm_llm_moe_w4a16_forward(a->llm, &kv, &a->token_id,
                                                    1u, 0u, 1, NULL, &am_s,
                                                    BM_LLM_MOE_GPU, NULL);
            bm_status s2 = bm_llm_moe_w4a16_paged_forward(
                a->llm, a->pd, &pkv, &a->token_id, 1, NULL, &am_p, NULL);
            if (s1 != BM_OK || s2 != BM_OK ||
                am_s != a->expected_am_strided ||
                am_p != a->expected_am_paged) {
                a->ok = 0;
                break;
            }
        }
    }
    return NULL;
}

static void test_concurrent_tsan_stress(id<MTLDevice> dev,
                                        id<MTLCommandQueue> q)
{
    rng_state rng = {.s = 0xA00Aull};
    bm_llm_moe_w4a16_desc d = {
        .layer =
            {
                .hidden_dim = 128u,
                .heads_q = 4u,
                .heads_kv = 2u,
                .head_dim = 64u,
                .attn_group_size = 32u,
                .attn_has_zeros = 1,
                .has_qk_norm = 1,
                .max_seq_len = 32u,
                .eps = 1e-6f,
                .rope_theta = 1000000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .moe =
                    {
                        .hidden = 128u,
                        .inter = 128u,
                        .num_experts = 4u,
                        .top_k = 2u,
                        .group_size = 32u,
                        .has_zeros = 1,
                        .router_mode = BM_MOE_ROUTER_SOFTMAX_TOPK,
                        .renorm = 1,
                    },
            },
        .num_layers = 2u,
        .vocab_size = 64u,
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };
    bm_llm_moe_w4a16_paged_kv_desc pd = {
        .batch = 1u,
        .seq_q = 1u,
        .max_seq_kv = 16u,
        .block_size = 16u,
        .num_blocks = 2u,
        .max_blocks_per_seq = 1u,
        .kv_format = BM_SDPA_KV_Q4,
        .kv_group_size = 64u,
        .kv_has_zeros = 1,
    };

    llm_fixture fx;
    init_llm_fixture(dev, &d, 1, 0, &rng, &fx);
    bm_llm_moe_w4a16 *llm = NULL;
    CHECK_STATUS(bm_llm_moe_w4a16_create(
                     (__bridge void *)dev, (__bridge void *)q, &d, &fx.w, &llm,
                     NULL, 0),
                 BM_OK, "tsan llm create");

    tsan_worker_arg args[4];
    const size_t kv_b = (size_t)2u * 32u * 64u * 2u;
    id<MTLBuffer> k0 = make_shared_buf(dev, kv_b, nil);
    id<MTLBuffer> v0 = make_shared_buf(dev, kv_b, nil);
    id<MTLBuffer> k1 = make_shared_buf(dev, kv_b, nil);
    id<MTLBuffer> v1 = make_shared_buf(dev, kv_b, nil);
    void *ka[2] = {(__bridge void *)k0, (__bridge void *)k1};
    void *va[2] = {(__bridge void *)v0, (__bridge void *)v1};
    bm_llm_moe_w4a16_kv_cache kv = {.k = ka, .v = va};

    const size_t toks = (size_t)pd.num_blocks * 2u * pd.block_size;
    id<MTLBuffer> pk[2], pv[2], pks[2], pvs[2], pkz[2], pvz[2];
    void *pka[2], *pva[2], *pksa[2], *pvsa[2], *pkza[2], *pvza[2];
    for (uint32_t l = 0u; l < 2u; l++) {
        pk[l] = make_shared_buf(dev, toks * 32u, nil);
        pv[l] = make_shared_buf(dev, toks * 32u, nil);
        pks[l] = make_shared_buf(dev, toks * 2u, nil);
        pvs[l] = make_shared_buf(dev, toks * 2u, nil);
        pkz[l] = make_shared_buf(dev, (toks + 1u) / 2u, nil);
        pvz[l] = make_shared_buf(dev, (toks + 1u) / 2u, nil);
        pka[l] = (__bridge void *)pk[l];
        pva[l] = (__bridge void *)pv[l];
        pksa[l] = (__bridge void *)pks[l];
        pvsa[l] = (__bridge void *)pvs[l];
        pkza[l] = (__bridge void *)pkz[l];
        pvza[l] = (__bridge void *)pvz[l];
    }
    id<MTLBuffer> bt = make_shared_buf(dev, 16u, nil);
    id<MTLBuffer> sl = make_shared_buf(dev, 16u, nil);
    ((uint32_t *)bt.contents)[0] = 0u;
    ((uint32_t *)sl.contents)[0] = 1u;
    bm_llm_moe_w4a16_paged_kv_cache pkv = {
        .k_cache = pka,
        .v_cache = pva,
        .k_scales = pksa,
        .v_scales = pvsa,
        .k_zeros = pkza,
        .v_zeros = pvza,
        .block_tables = (__bridge void *)bt,
        .seq_lens = (__bridge void *)sl,
    };

    for (uint32_t t = 0u; t < 4u; t++) {
        args[t].llm = llm;
        args[t].desc = &d;
        args[t].pd = &pd;
        args[t].dev = dev;
        args[t].tid = t;
        args[t].token_id = 5u + t * 11u;
        args[t].ok = 0;
        CHECK_STATUS(bm_llm_moe_w4a16_forward(llm, &kv, &args[t].token_id, 1u,
                                              0u, 1, NULL,
                                              &args[t].expected_am_strided,
                                              BM_LLM_MOE_GPU, NULL),
                     BM_OK, "tsan ref strided");
        CHECK_STATUS(bm_llm_moe_w4a16_paged_forward(
                         llm, &pd, &pkv, &args[t].token_id, 1, NULL,
                         &args[t].expected_am_paged, NULL),
                     BM_OK, "tsan ref paged");
    }

    pthread_t th[4];
    for (int t = 0; t < 4; t++) {
        CHECK(pthread_create(&th[t], NULL, tsan_worker, &args[t]) == 0,
              "pthread_create %d", t);
    }
    for (int t = 0; t < 4; t++) {
        pthread_join(th[t], NULL);
        CHECK(args[t].ok == 1, "tsan worker %d succeeded", t);
    }

    bm_llm_moe_w4a16_free(llm);
    free_llm_fixture(&fx);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        int run_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
        if (!run_hw) {
            run_non_hw_tests();
            if (g_failures == 0) {
                printf("test_llm_moe (non-hw): PASS\n");
            }
            return g_failures == 0 ? 0 : 1;
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "No Metal device available\n");
            return 77;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil, "command queue creation");

        test_single_layer_qwen3_and_mixtral(dev, q);
        test_multilayer_llm_strided_and_generate(dev, q);
        test_paged_kv_native_i8_q4_bit_exact(dev, q);
        test_error_paths_and_private_buffers(dev, q);
        test_mpsgraph_parity(dev, q);
        test_concurrent_tsan_stress(dev, q);

        if (g_failures == 0) {
            printf("test_llm_moe (hw): PASS\n");
        }
        return g_failures == 0 ? 0 : 1;
    }
}
