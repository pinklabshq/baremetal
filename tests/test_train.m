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

#include <baremetal/train.h>

static int g_fails = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_fails++;                                                         \
        }                                                                      \
    } while (0)

static uint64_t splitmix64(uint64_t *s)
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
    memcpy(&b, &h, sizeof b);
    return b;
}

static inline float f16_to_f32(uint16_t b)
{
    _Float16 h;
    memcpy(&h, &b, sizeof h);
    return (float)h;
}

static inline double load_d(const void *buf, size_t idx, bm_train_dtype dt)
{
    if (dt == BM_TRAIN_F32) {
        return (double)((const float *)buf)[idx];
    }
    return (double)f16_to_f32(((const uint16_t *)buf)[idx]);
}

static void fill_rand(void *buf, size_t n, bm_train_dtype dt, uint64_t seed,
                      double scale)
{
    uint64_t rng = seed;
    for (size_t i = 0u; i < n; i++) {
        int32_t v = (int32_t)(splitmix64(&rng) & 2047u) - 1024;
        float f = (float)(((double)v / 1024.0) * scale);
        if (dt == BM_TRAIN_F32) {
            ((float *)buf)[i] = f;
        } else {
            ((uint16_t *)buf)[i] = f32_to_f16(f);
        }
    }
}

static void fill_pos(void *buf, size_t n, bm_train_dtype dt, uint64_t seed,
                     double lo, double hi)
{
    uint64_t rng = seed;
    for (size_t i = 0u; i < n; i++) {
        double u = (double)(splitmix64(&rng) & 0xffffu) / 65535.0;
        float f = (float)(lo + u * (hi - lo));
        if (dt == BM_TRAIN_F32) {
            ((float *)buf)[i] = f;
        } else {
            ((uint16_t *)buf)[i] = f32_to_f16(f);
        }
    }
}

static int check_guard(const uint8_t *buf, size_t pre, size_t body, size_t post)
{
    for (size_t i = 0u; i < pre; i++) {
        if (buf[i] != 0xA5u) {
            return 0;
        }
    }
    for (size_t i = 0u; i < post; i++) {
        if (buf[pre + body + i] != 0xA5u) {
            return 0;
        }
    }
    return 1;
}

// ---------------------------------------------------------------------------
// 100%-Element Pure-Double Analytic References
// ---------------------------------------------------------------------------

static void ref_xent(const bm_train_xent_desc *desc, const void *logits,
                     const int32_t *targets, double *loss_ref,
                     double *dlogits_ref, bm_train_xent_summary *sum_ref)
{
    uint32_t N = desc->rows, V = desc->vocab;
    double ls = (double)desc->label_smoothing;
    double gs = (double)desc->grad_scale;
    double tot_loss = 0.0;
    uint32_t act = 0u;
    double *ex = (double *)malloc((size_t)V * sizeof(double));
    for (uint32_t r = 0u; r < N; r++) {
        int32_t y = targets[r];
        size_t base = (size_t)r * V;
        if (y == desc->ignore_index) {
            loss_ref[r] = 0.0;
            for (uint32_t v = 0u; v < V; v++) {
                dlogits_ref[base + v] = 0.0;
            }
            continue;
        }
        double m = -INFINITY;
        double sx = 0.0;
        for (uint32_t v = 0u; v < V; v++) {
            double x = load_d(logits, base + v, desc->dtype);
            if (x > m) {
                m = x;
            }
            sx += x;
        }
        double s = 0.0;
        for (uint32_t v = 0u; v < V; v++) {
            double x = load_d(logits, base + v, desc->dtype);
            ex[v] = exp(x - m);
            s += ex[v];
        }
        double lse = m + log(s);
        double xy = load_d(logits, base + (uint32_t)y, desc->dtype);
        double loss = lse - (1.0 - ls) * xy - (ls / (double)V) * sx;
        loss_ref[r] = loss;
        tot_loss += loss;
        act++;
        for (uint32_t v = 0u; v < V; v++) {
            double p = ex[v] / s;
            double q = (ls / (double)V) + ((v == (uint32_t)y) ? (1.0 - ls) : 0.0);
            dlogits_ref[base + v] = gs * (p - q);
        }
    }
    free(ex);
    if (sum_ref != NULL) {
        sum_ref->sum_loss = (float)tot_loss;
        sum_ref->mean_loss = act > 0u ? (float)(tot_loss / (double)act) : 0.0f;
        sum_ref->active_tokens = act;
        sum_ref->reserved = 0u;
    }
}

static void ref_adamw(const bm_train_adamw_desc *desc, const float *p_in,
                      const void *grad, const float *m_in, const float *v_in,
                      double extra_scale, double *p_ref, double *m_ref,
                      double *v_ref)
{
    double bc1 = 1.0 - pow((double)desc->beta1, (double)desc->step);
    double bc2 = 1.0 - pow((double)desc->beta2, (double)desc->step);
    double lr = (double)desc->lr;
    double wd = (double)desc->weight_decay;
    double b1 = (double)desc->beta1;
    double b2 = (double)desc->beta2;
    double eps = (double)desc->eps;
    double gs = (double)desc->grad_scale * extra_scale;
    for (uint64_t i = 0u; i < desc->count; i++) {
        double g = load_d(grad, (size_t)i, desc->grad_dtype) * gs;
        double m = b1 * (double)m_in[i] + (1.0 - b1) * g;
        double v = b2 * (double)v_in[i] + (1.0 - b2) * g * g;
        double p = (double)p_in[i] * (1.0 - lr * wd) -
                   (lr / bc1) * m / (sqrt(v / bc2) + eps);
        m_ref[i] = m;
        v_ref[i] = v;
        p_ref[i] = p;
    }
}

static void ref_sdpa_fwd_bwd(const bm_train_sdpa_desc *d, const void *q,
                             const void *k, const void *v, const void *do_in,
                             double *o_ref, double *lse_ref, double *dq_ref,
                             double *dk_ref, double *dv_ref)
{
    uint32_t B = d->batch, Hq = d->heads_q, Hkv = d->heads_kv;
    uint32_t Nq = d->seq_q, Nkv = d->seq_kv, D = d->head_dim;
    uint32_t gqa = Hq / Hkv;
    int64_t shift = (int64_t)Nkv - (int64_t)Nq;
    size_t kv_tot = (size_t)B * Hkv * Nkv * D;
    if (dk_ref != NULL) {
        memset(dk_ref, 0, kv_tot * sizeof(double));
    }
    if (dv_ref != NULL) {
        memset(dv_ref, 0, kv_tot * sizeof(double));
    }
    double *p_mat = (double *)malloc((size_t)Nq * Nkv * sizeof(double));
    for (uint32_t b = 0u; b < B; b++) {
        for (uint32_t hq = 0u; hq < Hq; hq++) {
            uint32_t hkv = hq / gqa;
            size_t qh = ((size_t)b * Hq + hq) * Nq;
            size_t kvh = ((size_t)b * Hkv + hkv) * Nkv;
            for (uint32_t i = 0u; i < Nq; i++) {
                double m = -INFINITY;
                for (uint32_t j = 0u; j < Nkv; j++) {
                    if (d->causal && (int64_t)j > (int64_t)i + shift) {
                        p_mat[(size_t)i * Nkv + j] = -INFINITY;
                        continue;
                    }
                    double dot = 0.0;
                    for (uint32_t c = 0u; c < D; c++) {
                        dot += load_d(q, (qh + i) * D + c, d->dtype) *
                               load_d(k, (kvh + j) * D + c, d->dtype);
                    }
                    double s = dot * (double)d->scale;
                    p_mat[(size_t)i * Nkv + j] = s;
                    if (s > m) {
                        m = s;
                    }
                }
                double l = 0.0;
                for (uint32_t j = 0u; j < Nkv; j++) {
                    double s = p_mat[(size_t)i * Nkv + j];
                    double ev = (s > -INFINITY) ? exp(s - m) : 0.0;
                    p_mat[(size_t)i * Nkv + j] = ev;
                    l += ev;
                }
                lse_ref[qh + i] = m + log(l);
                for (uint32_t j = 0u; j < Nkv; j++) {
                    p_mat[(size_t)i * Nkv + j] /= l;
                }
                for (uint32_t c = 0u; c < D; c++) {
                    double acc = 0.0;
                    for (uint32_t j = 0u; j < Nkv; j++) {
                        acc += p_mat[(size_t)i * Nkv + j] *
                               load_d(v, (kvh + j) * D + c, d->dtype);
                    }
                    o_ref[(qh + i) * D + c] = acc;
                }
            }
            if (do_in == NULL || dq_ref == NULL || dk_ref == NULL ||
                dv_ref == NULL) {
                continue;
            }
            for (uint32_t i = 0u; i < Nq; i++) {
                double di = 0.0;
                for (uint32_t c = 0u; c < D; c++) {
                    di += o_ref[(qh + i) * D + c] *
                          load_d(do_in, (qh + i) * D + c, d->dtype);
                }
                for (uint32_t c = 0u; c < D; c++) {
                    dq_ref[(qh + i) * D + c] = 0.0;
                }
                for (uint32_t j = 0u; j < Nkv; j++) {
                    double pij = p_mat[(size_t)i * Nkv + j];
                    if (pij == 0.0) {
                        continue;
                    }
                    double dp = 0.0;
                    for (uint32_t c = 0u; c < D; c++) {
                        double dov = load_d(do_in, (qh + i) * D + c, d->dtype);
                        dp += dov * load_d(v, (kvh + j) * D + c, d->dtype);
                        dv_ref[(kvh + j) * D + c] += pij * dov;
                    }
                    double ds = pij * (dp - di) * (double)d->scale;
                    for (uint32_t c = 0u; c < D; c++) {
                        dq_ref[(qh + i) * D + c] +=
                            ds * load_d(k, (kvh + j) * D + c, d->dtype);
                        dk_ref[(kvh + j) * D + c] +=
                            ds * load_d(q, (qh + i) * D + c, d->dtype);
                    }
                }
            }
        }
    }
    free(p_mat);
}

static void ref_rmsnorm_bwd(const bm_train_rmsnorm_desc *desc, const void *x,
                            const void *w, const void *dy, double *dx_ref,
                            double *dw_ref)
{
    uint32_t N = desc->rows, D = desc->dim;
    memset(dw_ref, 0, (size_t)D * sizeof(double));
    for (uint32_t r = 0u; r < N; r++) {
        size_t base = (size_t)r * D;
        double ss = 0.0, yx = 0.0;
        for (uint32_t j = 0u; j < D; j++) {
            double xv = load_d(x, base + j, desc->dtype);
            double wv = load_d(w, j, desc->dtype);
            double gv = load_d(dy, base + j, desc->dtype);
            ss += xv * xv;
            yx += (gv * wv) * xv;
        }
        double inv = 1.0 / sqrt(ss / (double)D + (double)desc->eps);
        double coeff = inv * inv * (yx / (double)D);
        for (uint32_t j = 0u; j < D; j++) {
            double xv = load_d(x, base + j, desc->dtype);
            double wv = load_d(w, j, desc->dtype);
            double gv = load_d(dy, base + j, desc->dtype);
            dx_ref[base + j] = inv * (gv * wv - coeff * xv);
            dw_ref[j] += gv * xv * inv;
        }
    }
}

static void ref_swiglu_bwd(const bm_train_swiglu_desc *desc, const void *gate,
                           const void *up, const void *dy, double *dg_ref,
                           double *du_ref)
{
    for (uint64_t i = 0u; i < desc->count; i++) {
        double g = load_d(gate, (size_t)i, desc->dtype);
        double u = load_d(up, (size_t)i, desc->dtype);
        double y = load_d(dy, (size_t)i, desc->dtype);
        double sig = 1.0 / (1.0 + exp(-g));
        double silu = g * sig;
        double dsilu = sig + silu * (1.0 - sig);
        du_ref[i] = y * silu;
        dg_ref[i] = y * u * dsilu;
    }
}

static void check_array(const char *tag, const void *got, const double *ref,
                        size_t n, bm_train_dtype dt, double abs_tol,
                        double rel_tol)
{
    double max_err = 0.0;
    size_t bad = 0u;
    for (size_t i = 0u; i < n; i++) {
        double g = load_d(got, i, dt);
        double r = ref[i];
        double err = fabs(g - r);
        double tol = abs_tol + rel_tol * fabs(r);
        if (!isfinite(g) || err > tol) {
            if (bad == 0u) {
                fprintf(stderr,
                        "  %s first mismatch idx=%zu got=%.6g ref=%.6g "
                        "err=%.3e tol=%.3e\n",
                        tag, i, g, r, err, tol);
            }
            bad++;
        }
        if (isfinite(err) && err > max_err) {
            max_err = err;
        }
    }
    CHECK(bad == 0u, "%s: bad=%zu/%zu max_err=%.3e", tag, bad, n, max_err);
}

// ---------------------------------------------------------------------------
// Finite-Difference Numerical Gradient Checks: (f(x+eps) - f(x-eps)) / (2*eps)
// ---------------------------------------------------------------------------

static void test_finite_diff(void)
{
    const double h = 1e-4;

    // 1. Cross-Entropy (label_smoothing = 0.0 and 0.15, with ignore_index)
    for (int ls_i = 0; ls_i < 2; ls_i++) {
        bm_train_xent_desc xd = {
            .rows = 4u,
            .vocab = 19u,
            .ignore_index = -100,
            .label_smoothing = ls_i ? 0.15f : 0.0f,
            .grad_scale = 0.33333334f,
            .dtype = BM_TRAIN_F32,
        };
        float logits[4 * 19], dlogits[4 * 19], loss[4];
        int32_t targets[4] = {3, -100, 18, 0};
        fill_rand(logits, 4u * 19u, BM_TRAIN_F32, 101u + (uint64_t)ls_i, 2.0);
        CHECK(bm_cpu_train_xent(&xd, logits, targets, loss, dlogits, NULL, 1u) ==
                  BM_OK,
              "xent fd run");
        double max_fd = 0.0;
        for (uint32_t r = 0u; r < xd.rows; r++) {
            for (uint32_t v = 0u; v < xd.vocab; v++) {
                double base_x = (double)logits[r * xd.vocab + v];
                double lp = 0.0, lm = 0.0;
                for (int sgn = -1; sgn <= 1; sgn += 2) {
                    double row[19];
                    double mx = -INFINITY, sx = 0.0;
                    for (uint32_t k = 0u; k < xd.vocab; k++) {
                        row[k] = (double)logits[r * xd.vocab + k] +
                                 (k == v ? sgn * h : 0.0);
                        if (row[k] > mx) {
                            mx = row[k];
                        }
                        sx += row[k];
                    }
                    double sum_e = 0.0;
                    for (uint32_t k = 0u; k < xd.vocab; k++) {
                        sum_e += exp(row[k] - mx);
                    }
                    double fval = 0.0;
                    if (targets[r] != xd.ignore_index) {
                        double ls = (double)xd.label_smoothing;
                        fval = (double)xd.grad_scale *
                               ((mx + log(sum_e)) - (1.0 - ls) * row[targets[r]] -
                                (ls / (double)xd.vocab) * sx);
                    }
                    if (sgn > 0) {
                        lp = fval;
                    } else {
                        lm = fval;
                    }
                }
                double fd = (lp - lm) / (2.0 * h);
                double err = fabs((double)dlogits[r * xd.vocab + v] - fd);
                if (err > max_fd) {
                    max_fd = err;
                }
                CHECK(err < 1e-4, "xent fd ls=%d (%u,%u) got=%g fd=%g", ls_i, r,
                      v, dlogits[r * xd.vocab + v], fd);
                (void)base_x;
            }
        }
    }

    // 2. RMSNorm Backward finite-difference check on both dX and dWeight
    {
        bm_train_rmsnorm_desc rd = {
            .rows = 3u, .dim = 17u, .eps = 1e-5f, .dtype = BM_TRAIN_F32};
        float x[3 * 17], w[17], dy[3 * 17], dx[3 * 17], dw[17];
        fill_rand(x, 51u, BM_TRAIN_F32, 201u, 1.5);
        fill_rand(w, 17u, BM_TRAIN_F32, 202u, 1.2);
        fill_rand(dy, 51u, BM_TRAIN_F32, 203u, 1.0);
        CHECK(bm_cpu_train_rmsnorm_bwd(&rd, x, w, dy, dx, dw, 1u) == BM_OK,
              "rmsnorm fd run");

        for (uint32_t i = 0u; i < 51u; i++) {
            double xp[51], xm[51];
            for (uint32_t k = 0u; k < 51u; k++) {
                xp[k] = x[k];
                xm[k] = x[k];
            }
            xp[i] += h;
            xm[i] -= h;
            double fp = 0.0, fm = 0.0;
            for (uint32_t r = 0u; r < 3u; r++) {
                double ssp = 0.0, ssm = 0.0;
                for (uint32_t j = 0u; j < 17u; j++) {
                    ssp += xp[r * 17u + j] * xp[r * 17u + j];
                    ssm += xm[r * 17u + j] * xm[r * 17u + j];
                }
                double rp = 1.0 / sqrt(ssp / 17.0 + (double)rd.eps);
                double rm = 1.0 / sqrt(ssm / 17.0 + (double)rd.eps);
                for (uint32_t j = 0u; j < 17u; j++) {
                    fp += dy[r * 17u + j] * xp[r * 17u + j] * rp * w[j];
                    fm += dy[r * 17u + j] * xm[r * 17u + j] * rm * w[j];
                }
            }
            double fd = (fp - fm) / (2.0 * h);
            CHECK(fabs((double)dx[i] - fd) < 2e-4, "rmsnorm dx fd i=%u", i);
        }
        for (uint32_t j = 0u; j < 17u; j++) {
            double fp = 0.0, fm = 0.0;
            for (uint32_t r = 0u; r < 3u; r++) {
                double ss = 0.0;
                for (uint32_t c = 0u; c < 17u; c++) {
                    ss += (double)x[r * 17u + c] * (double)x[r * 17u + c];
                }
                double inv = 1.0 / sqrt(ss / 17.0 + (double)rd.eps);
                fp += dy[r * 17u + j] * x[r * 17u + j] * inv * (w[j] + h);
                fm += dy[r * 17u + j] * x[r * 17u + j] * inv * (w[j] - h);
            }
            double fd = (fp - fm) / (2.0 * h);
            CHECK(fabs((double)dw[j] - fd) < 2e-4, "rmsnorm dw fd j=%u", j);
        }
    }

    // 3. SwiGLU Backward finite-difference check
    {
        bm_train_swiglu_desc sd = {.count = 33u, .dtype = BM_TRAIN_F32};
        float g[33], u[33], dy[33], dg[33], du[33];
        fill_rand(g, 33u, BM_TRAIN_F32, 301u, 3.0);
        fill_rand(u, 33u, BM_TRAIN_F32, 302u, 2.0);
        fill_rand(dy, 33u, BM_TRAIN_F32, 303u, 1.5);
        CHECK(bm_cpu_train_swiglu_bwd(&sd, g, u, dy, dg, du, 1u) == BM_OK,
              "swiglu fd run");
        for (uint32_t i = 0u; i < 33u; i++) {
            double gp = g[i] + h, gm = g[i] - h;
            double fp = dy[i] * (gp / (1.0 + exp(-gp))) * u[i];
            double fm = dy[i] * (gm / (1.0 + exp(-gm))) * u[i];
            double fd_g = (fp - fm) / (2.0 * h);
            double up_v = u[i] + h, um_v = u[i] - h;
            double silu = (double)g[i] / (1.0 + exp(-(double)g[i]));
            double fd_u = (dy[i] * silu * up_v - dy[i] * silu * um_v) / (2.0 * h);
            CHECK(fabs((double)dg[i] - fd_g) < 2e-4, "swiglu dg fd i=%u", i);
            CHECK(fabs((double)du[i] - fd_u) < 2e-4, "swiglu du fd i=%u", i);
        }
    }

    // 4. FlashAttention-2 Backward finite-difference check (causal + GQA, D=64)
    {
        bm_train_sdpa_desc ad = {
            .batch = 1u,
            .heads_q = 4u,
            .heads_kv = 2u,
            .seq_q = 5u,
            .seq_kv = 7u,
            .head_dim = 64u,
            .scale = 1.0f / 8.0f,
            .causal = 1,
            .dtype = BM_TRAIN_F32,
        };
        size_t qn = (size_t)ad.batch * ad.heads_q * ad.seq_q * ad.head_dim;
        size_t kvn = (size_t)ad.batch * ad.heads_kv * ad.seq_kv * ad.head_dim;
        size_t lsen = (size_t)ad.batch * ad.heads_q * ad.seq_q;
        float *q = (float *)malloc(qn * sizeof(float));
        float *k = (float *)malloc(kvn * sizeof(float));
        float *v = (float *)malloc(kvn * sizeof(float));
        float *o = (float *)malloc(qn * sizeof(float));
        float *do_in = (float *)malloc(qn * sizeof(float));
        float *lse = (float *)malloc(lsen * sizeof(float));
        float *dq = (float *)malloc(qn * sizeof(float));
        float *dk = (float *)malloc(kvn * sizeof(float));
        float *dv = (float *)malloc(kvn * sizeof(float));
        double *o_tmp = (double *)malloc(qn * sizeof(double));
        double *lse_tmp = (double *)malloc(lsen * sizeof(double));
        fill_rand(q, qn, BM_TRAIN_F32, 401u, 0.8);
        fill_rand(k, kvn, BM_TRAIN_F32, 402u, 0.8);
        fill_rand(v, kvn, BM_TRAIN_F32, 403u, 0.8);
        fill_rand(do_in, qn, BM_TRAIN_F32, 404u, 0.8);

        CHECK(bm_cpu_train_sdpa_fwd_lse(&ad, q, k, v, o, lse, 1u) == BM_OK,
              "sdpa fd fwd");
        CHECK(bm_cpu_train_sdpa_bwd(&ad, q, k, v, o, do_in, lse, dq, dk, dv,
                                    1u) == BM_OK,
              "sdpa fd bwd");

        // Probe 24 stratified elements each across dQ, dK, dV
        uint64_t rng = 409u;
        for (int s = 0; s < 24; s++) {
            size_t iq = (size_t)(splitmix64(&rng) % qn);
            float orig = q[iq];
            q[iq] = (float)((double)orig + h);
            ref_sdpa_fwd_bwd(&ad, q, k, v, NULL, o_tmp, lse_tmp, NULL, NULL,
                             NULL);
            double fp = 0.0;
            for (size_t t = 0u; t < qn; t++) {
                fp += o_tmp[t] * (double)do_in[t];
            }
            q[iq] = (float)((double)orig - h);
            ref_sdpa_fwd_bwd(&ad, q, k, v, NULL, o_tmp, lse_tmp, NULL, NULL,
                             NULL);
            double fm = 0.0;
            for (size_t t = 0u; t < qn; t++) {
                fm += o_tmp[t] * (double)do_in[t];
            }
            q[iq] = orig;
            double fd = (fp - fm) / (2.0 * h);
            CHECK(fabs((double)dq[iq] - fd) < 5e-4, "sdpa dQ fd idx=%zu", iq);

            size_t ik = (size_t)(splitmix64(&rng) % kvn);
            orig = k[ik];
            k[ik] = (float)((double)orig + h);
            ref_sdpa_fwd_bwd(&ad, q, k, v, NULL, o_tmp, lse_tmp, NULL, NULL,
                             NULL);
            fp = 0.0;
            for (size_t t = 0u; t < qn; t++) {
                fp += o_tmp[t] * (double)do_in[t];
            }
            k[ik] = (float)((double)orig - h);
            ref_sdpa_fwd_bwd(&ad, q, k, v, NULL, o_tmp, lse_tmp, NULL, NULL,
                             NULL);
            fm = 0.0;
            for (size_t t = 0u; t < qn; t++) {
                fm += o_tmp[t] * (double)do_in[t];
            }
            k[ik] = orig;
            fd = (fp - fm) / (2.0 * h);
            CHECK(fabs((double)dk[ik] - fd) < 5e-4, "sdpa dK fd idx=%zu", ik);

            size_t iv = (size_t)(splitmix64(&rng) % kvn);
            orig = v[iv];
            v[iv] = (float)((double)orig + h);
            ref_sdpa_fwd_bwd(&ad, q, k, v, NULL, o_tmp, lse_tmp, NULL, NULL,
                             NULL);
            fp = 0.0;
            for (size_t t = 0u; t < qn; t++) {
                fp += o_tmp[t] * (double)do_in[t];
            }
            v[iv] = (float)((double)orig - h);
            ref_sdpa_fwd_bwd(&ad, q, k, v, NULL, o_tmp, lse_tmp, NULL, NULL,
                             NULL);
            fm = 0.0;
            for (size_t t = 0u; t < qn; t++) {
                fm += o_tmp[t] * (double)do_in[t];
            }
            v[iv] = orig;
            fd = (fp - fm) / (2.0 * h);
            CHECK(fabs((double)dv[iv] - fd) < 5e-4, "sdpa dV fd idx=%zu", iv);
        }
        free(q);
        free(k);
        free(v);
        free(o);
        free(do_in);
        free(lse);
        free(dq);
        free(dk);
        free(dv);
        free(o_tmp);
        free(lse_tmp);
    }
}

// ---------------------------------------------------------------------------
// Non-HW CPU Validation, Reference Parity, Traps, Canaries, & 4-Thread TSan
// ---------------------------------------------------------------------------

static void test_cpu_validation(void)
{
    CHECK(bm_train_dtype_bytes(BM_TRAIN_F32) == 4u, "dtype f32");
    CHECK(bm_train_dtype_bytes(BM_TRAIN_F16) == 2u, "dtype f16");
    CHECK(bm_train_dtype_bytes((bm_train_dtype)99) == 0u, "dtype invalid");

    bm_train_xent_desc xd = {
        4u, 16u, -100, 0.0f, 1.0f, BM_TRAIN_F32,
    };
    CHECK(bm_train_xent_desc_check(NULL) == BM_ERR_ARG, "xent null");
    CHECK(bm_train_xent_desc_check(&xd) == BM_OK, "xent valid");
    xd.label_smoothing = 1.0f;
    CHECK(bm_train_xent_desc_check(&xd) == BM_ERR_RANGE, "xent ls=1");
    xd.label_smoothing = -0.1f;
    CHECK(bm_train_xent_desc_check(&xd) == BM_ERR_RANGE, "xent ls<0");
    xd.label_smoothing = 0.0f;
    xd.grad_scale = NAN;
    CHECK(bm_train_xent_desc_check(&xd) == BM_ERR_ARG, "xent nan scale");
    xd.grad_scale = 1.0f;
    float dummy_f[64] = {0};
    int32_t bad_t[4] = {0, 16, 1, 2};
    CHECK(bm_cpu_train_xent(&xd, dummy_f, bad_t, NULL, dummy_f, NULL, 1u) ==
              BM_ERR_RANGE,
          "xent oob target");
    CHECK(bm_cpu_train_xent(&xd, dummy_f, bad_t, NULL, dummy_f + 1, NULL, 1u) ==
              BM_ERR_ARG,
          "xent partial overlap");

    bm_train_adamw_desc aw = {16u,  1u,    1e-3f, 0.9f,        0.999f,
                              1e-8f, 0.01f, 1.0f,  BM_TRAIN_F32};
    CHECK(bm_train_adamw_desc_check(&aw) == BM_OK, "adamw valid");
    aw.step = 0u;
    CHECK(bm_train_adamw_desc_check(&aw) == BM_ERR_RANGE, "adamw step=0");
    aw.step = 1u;
    aw.beta1 = 1.0f;
    CHECK(bm_train_adamw_desc_check(&aw) == BM_ERR_RANGE, "adamw b1=1");
    aw.beta1 = 0.9f;
    uint16_t mf16[16];
    CHECK(bm_cpu_train_adamw(&aw, dummy_f, dummy_f + 16, dummy_f + 32,
                             dummy_f + 48, mf16, 1u) == BM_ERR_ARG,
          "adamw f32 rejects model_f16");

    bm_train_sdpa_desc sd = {1u, 4u, 2u, 16u, 16u, 64u, 0.125f, 1, BM_TRAIN_F16};
    CHECK(bm_train_sdpa_desc_check(&sd) == BM_OK, "sdpa valid");
    sd.heads_kv = 3u;
    CHECK(bm_train_sdpa_desc_check(&sd) == BM_ERR_ARG, "sdpa bad gqa");
    sd.heads_kv = 2u;
    sd.head_dim = 96u;
    CHECK(bm_train_sdpa_desc_check(&sd) == BM_ERR_UNSUPPORTED, "sdpa bad D");
    sd.head_dim = 64u;
    sd.seq_kv = 8u;
    CHECK(bm_train_sdpa_desc_check(&sd) == BM_ERR_RANGE, "sdpa causal nkv<nq");

    bm_train_rmsnorm_desc rd = {4u, 16u, 1e-5f, BM_TRAIN_F32};
    CHECK(bm_train_rmsnorm_desc_check(&rd) == BM_OK, "rms valid");
    rd.eps = 0.0f;
    CHECK(bm_train_rmsnorm_desc_check(&rd) == BM_ERR_RANGE, "rms eps=0");

    bm_train_swiglu_desc sw = {16u, BM_TRAIN_F16};
    CHECK(bm_train_swiglu_desc_check(&sw) == BM_OK, "swiglu valid");
    sw.count = 0u;
    CHECK(bm_train_swiglu_desc_check(&sw) == BM_ERR_RANGE, "swiglu count=0");
}

static void test_cpu_ops_and_traps(void)
{
    // Cross-Entropy: F32/F16, odd vocab, ignore_index, all-ignored,
    // label_smoothing, in-place dlogits == logits, guard canaries
    const uint32_t vocabs[3] = {1u, 257u, 1024u};
    for (int dti = 0; dti < 2; dti++) {
        bm_train_dtype dt = dti ? BM_TRAIN_F16 : BM_TRAIN_F32;
        size_t eb = bm_train_dtype_bytes(dt);
        for (int vi = 0; vi < 3; vi++) {
            uint32_t N = 9u, V = vocabs[vi];
            bm_train_xent_desc xd = {
                .rows = N,
                .vocab = V,
                .ignore_index = -100,
                .label_smoothing = (vi == 1) ? 0.1f : 0.0f,
                .grad_scale = 0.25f,
                .dtype = dt,
            };
            size_t bytes = (size_t)N * V * eb;
            uint8_t *logits = (uint8_t *)malloc(bytes);
            uint8_t *dl_raw = (uint8_t *)malloc(bytes + 128u);
            memset(dl_raw, 0xA5, bytes + 128u);
            uint8_t *dlogits = dl_raw + 64u;
            int32_t *targets = (int32_t *)malloc(N * sizeof(int32_t));
            float *loss = (float *)malloc(N * sizeof(float));
            double *loss_ref = (double *)malloc(N * sizeof(double));
            double *dl_ref = (double *)malloc((size_t)N * V * sizeof(double));
            fill_rand(logits, (size_t)N * V, dt, 1000u + (uint64_t)vi * 10u + (uint64_t)dti,
                      3.0);
            for (uint32_t r = 0u; r < N; r++) {
                targets[r] = (r == 2u || r == 7u) ? -100 : (int32_t)((r * 37u) % V);
            }
            bm_train_xent_summary s_got, s_ref;
            ref_xent(&xd, logits, targets, loss_ref, dl_ref, &s_ref);
            CHECK(bm_cpu_train_xent(&xd, logits, targets, loss, dlogits, &s_got,
                                    0u) == BM_OK,
                  "cpu xent");
            CHECK(check_guard(dl_raw, 64u, bytes, 64u), "cpu xent canary");
            check_array("cpu_xent_loss", loss, loss_ref, N, BM_TRAIN_F32, 2e-5,
                        2e-5);
            check_array("cpu_xent_dl", dlogits, dl_ref, (size_t)N * V, dt,
                        dt == BM_TRAIN_F16 ? 2e-3 : 2e-5,
                        dt == BM_TRAIN_F16 ? 2e-3 : 2e-5);
            CHECK(s_got.active_tokens == s_ref.active_tokens, "xent active");
            CHECK(fabs((double)s_got.mean_loss - (double)s_ref.mean_loss) < 1e-4,
                  "xent mean_loss");

            // In-place dlogits == logits
            uint8_t *inp = (uint8_t *)malloc(bytes);
            memcpy(inp, logits, bytes);
            CHECK(bm_cpu_train_xent(&xd, inp, targets, loss, inp, NULL, 2u) ==
                      BM_OK,
                  "cpu xent inplace");
            CHECK(memcmp(inp, dlogits, bytes) == 0, "cpu xent inplace exact");

            // All-ignored rows
            for (uint32_t r = 0u; r < N; r++) {
                targets[r] = -100;
            }
            CHECK(bm_cpu_train_xent(&xd, logits, targets, loss, inp, &s_got,
                                    2u) == BM_OK,
                  "cpu xent all ignored");
            CHECK(s_got.active_tokens == 0u && s_got.mean_loss == 0.0f &&
                      s_got.sum_loss == 0.0f,
                  "cpu xent all ignored summary");

            free(logits);
            free(dl_raw);
            free(targets);
            free(loss);
            free(loss_ref);
            free(dl_ref);
            free(inp);
        }
    }

    // AdamW (FP32 + mixed FP16 + multi-tensor) & Grad-Norm
    for (int dti = 0; dti < 2; dti++) {
        bm_train_dtype gdt = dti ? BM_TRAIN_F16 : BM_TRAIN_F32;
        uint64_t n = 4099u;
        bm_train_adamw_desc aw = {n,     7u,    1e-3f, 0.9f, 0.999f,
                                  1e-8f, 0.02f, 0.5f,  gdt};
        float *p0 = (float *)malloc(n * sizeof(float));
        float *m0 = (float *)malloc(n * sizeof(float));
        float *v0 = (float *)malloc(n * sizeof(float));
        float *p = (float *)malloc(n * sizeof(float));
        float *m = (float *)malloc(n * sizeof(float));
        float *v = (float *)malloc(n * sizeof(float));
        void *g = malloc(n * bm_train_dtype_bytes(gdt));
        uint16_t *mf16 = dti ? (uint16_t *)malloc(n * sizeof(uint16_t)) : NULL;
        double *pr = (double *)malloc(n * sizeof(double));
        double *mr = (double *)malloc(n * sizeof(double));
        double *vr = (double *)malloc(n * sizeof(double));
        fill_rand(p0, n, BM_TRAIN_F32, 2001u, 2.0);
        fill_rand(m0, n, BM_TRAIN_F32, 2002u, 0.5);
        fill_pos(v0, n, BM_TRAIN_F32, 2003u, 0.001, 0.5);
        fill_rand(g, n, gdt, 2004u, 1.5);
        memcpy(p, p0, n * sizeof(float));
        memcpy(m, m0, n * sizeof(float));
        memcpy(v, v0, n * sizeof(float));
        ref_adamw(&aw, p0, g, m0, v0, 1.0, pr, mr, vr);
        CHECK(bm_cpu_train_adamw(&aw, p, g, m, v, mf16, 0u) == BM_OK,
              "cpu adamw");
        check_array("cpu_adamw_p", p, pr, n, BM_TRAIN_F32, 2e-6, 2e-6);
        check_array("cpu_adamw_m", m, mr, n, BM_TRAIN_F32, 2e-6, 2e-6);
        check_array("cpu_adamw_v", v, vr, n, BM_TRAIN_F32, 2e-6, 2e-6);
        if (mf16 != NULL) {
            check_array("cpu_adamw_mf16", mf16, pr, n, BM_TRAIN_F16, 2e-3,
                        2e-3);
        }

        // Grad-norm check (clipped & unclipped)
        bm_train_grad_cpu_tensor gt[2] = {
            {g, 1500u},
            {(const uint8_t *)g + 1500u * bm_train_dtype_bytes(gdt), n - 1500u},
        };
        double ss = 0.0;
        for (uint64_t i = 0u; i < n; i++) {
            double gv = load_d(g, i, gdt);
            ss += gv * gv;
        }
        double exp_norm = sqrt(ss);
        bm_train_grad_norm_out gno;
        CHECK(bm_cpu_train_grad_norm(gt, 2u, gdt, 1.0f, 1e-6f, &gno, 0u) ==
                  BM_OK,
              "cpu gnorm");
        CHECK(fabs((double)gno.norm - exp_norm) < 1e-4 * (1.0 + exp_norm),
              "cpu gnorm val");
        double exp_clip = fmin(1.0, 1.0 / (exp_norm + 1e-6));
        CHECK(fabs((double)gno.clip_scale - exp_clip) < 1e-5, "cpu gnorm clip");

        free(p0);
        free(m0);
        free(v0);
        free(p);
        free(m);
        free(v);
        free(g);
        free(mf16);
        free(pr);
        free(mr);
        free(vr);
    }

    // RMSNorm Backward + FP16 large-cancellation trap (strict float32 acc!)
    {
        uint32_t N = 64u, D = 256u;
        bm_train_rmsnorm_desc rd = {N, D, 1e-5f, BM_TRAIN_F16};
        uint16_t *x = (uint16_t *)malloc((size_t)N * D * 2u);
        uint16_t *w = (uint16_t *)malloc((size_t)D * 2u);
        uint16_t *dy = (uint16_t *)malloc((size_t)N * D * 2u);
        uint16_t *dx = (uint16_t *)malloc((size_t)N * D * 2u);
        uint16_t *dw = (uint16_t *)malloc((size_t)D * 2u);
        double *dx_r = (double *)malloc((size_t)N * D * sizeof(double));
        double *dw_r = (double *)malloc((size_t)D * sizeof(double));
        for (uint32_t j = 0u; j < D; j++) {
            w[j] = f32_to_f16(1.0f);
        }
        for (uint32_t r = 0u; r < N; r++) {
            for (uint32_t j = 0u; j < D; j++) {
                x[(size_t)r * D + j] = f32_to_f16(1.0f);
                // Alternating +100 / -100 cancellation trap on dWeight sum!
                float g = (r < 62u) ? ((r & 1u) ? -100.0f : 100.0f) : 0.5f;
                dy[(size_t)r * D + j] = f32_to_f16(g);
            }
        }
        ref_rmsnorm_bwd(&rd, x, w, dy, dx_r, dw_r);
        CHECK(bm_cpu_train_rmsnorm_bwd(&rd, x, w, dy, dx, dw, 0u) == BM_OK,
              "cpu rmsnorm cancel");
        check_array("cpu_rms_cancel_dx", dx, dx_r, (size_t)N * D, BM_TRAIN_F16,
                    2e-3, 2e-3);
        check_array("cpu_rms_cancel_dw", dw, dw_r, D, BM_TRAIN_F16, 2e-3, 2e-3);
        free(x);
        free(w);
        free(dy);
        free(dx);
        free(dw);
        free(dx_r);
        free(dw_r);
    }

    // SwiGLU Backward (F32 + F16 + in-place + extreme +-100 gate)
    for (int dti = 0; dti < 2; dti++) {
        bm_train_dtype dt = dti ? BM_TRAIN_F16 : BM_TRAIN_F32;
        uint64_t n = 4099u;
        bm_train_swiglu_desc sd = {n, dt};
        size_t b = n * bm_train_dtype_bytes(dt);
        void *g = malloc(b), *u = malloc(b), *dy = malloc(b);
        void *dg = malloc(b), *du = malloc(b);
        double *dgr = (double *)malloc(n * sizeof(double));
        double *dur = (double *)malloc(n * sizeof(double));
        fill_rand(g, n, dt, 3001u, 4.0);
        fill_rand(u, n, dt, 3002u, 2.0);
        fill_rand(dy, n, dt, 3003u, 1.5);
        if (dt == BM_TRAIN_F32) {
            ((float *)g)[0] = -120.0f;
            ((float *)g)[1] = 120.0f;
        }
        ref_swiglu_bwd(&sd, g, u, dy, dgr, dur);
        CHECK(bm_cpu_train_swiglu_bwd(&sd, g, u, dy, dg, du, 0u) == BM_OK,
              "cpu swiglu");
        check_array("cpu_swiglu_dg", dg, dgr, n, dt,
                    dt == BM_TRAIN_F16 ? 3e-3 : 2e-5,
                    dt == BM_TRAIN_F16 ? 3e-3 : 2e-5);
        check_array("cpu_swiglu_du", du, dur, n, dt,
                    dt == BM_TRAIN_F16 ? 3e-3 : 2e-5,
                    dt == BM_TRAIN_F16 ? 3e-3 : 2e-5);
        // In-place dgate == gate, dup == up
        CHECK(bm_cpu_train_swiglu_bwd(&sd, g, u, dy, g, u, 2u) == BM_OK,
              "cpu swiglu inplace");
        CHECK(memcmp(g, dg, b) == 0 && memcmp(u, du, b) == 0,
              "cpu swiglu inplace exact");
        free(g);
        free(u);
        free(dy);
        free(dg);
        free(du);
        free(dgr);
        free(dur);
    }
}

typedef struct cpu_tsan_arg {
    uint64_t seed;
    int fails;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *varg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)varg;
    for (int it = 0; it < 3; it++) {
        bm_train_xent_desc xd = {8u, 128u, -100, 0.05f, 0.125f, BM_TRAIN_F16};
        uint16_t lx[8 * 128], dlx[8 * 128];
        int32_t tg[8] = {1, 2, -100, 7, 15, 31, 63, 127};
        float ls[8];
        fill_rand(lx, 1024u, BM_TRAIN_F16, a->seed + (uint64_t)it, 2.0);
        if (bm_cpu_train_xent(&xd, lx, tg, ls, dlx, NULL, 2u) != BM_OK) {
            a->fails++;
        }

        bm_train_rmsnorm_desc rd = {16u, 128u, 1e-5f, BM_TRAIN_F32};
        float x[16 * 128], w[128], dy[16 * 128], dx[16 * 128], dw[128];
        fill_rand(x, 2048u, BM_TRAIN_F32, a->seed + 10u, 1.0);
        fill_rand(w, 128u, BM_TRAIN_F32, a->seed + 11u, 1.0);
        fill_rand(dy, 2048u, BM_TRAIN_F32, a->seed + 12u, 1.0);
        if (bm_cpu_train_rmsnorm_bwd(&rd, x, w, dy, dx, dw, 2u) != BM_OK) {
            a->fails++;
        }

        bm_train_adamw_desc aw = {256u,  3u,    1e-3f, 0.9f,        0.999f,
                                  1e-8f, 0.01f, 1.0f,  BM_TRAIN_F32};
        float p[256], g[256], m[256], v[256];
        fill_rand(p, 256u, BM_TRAIN_F32, a->seed + 20u, 1.0);
        fill_rand(g, 256u, BM_TRAIN_F32, a->seed + 21u, 1.0);
        memset(m, 0, sizeof m);
        memset(v, 0, sizeof v);
        if (bm_cpu_train_adamw(&aw, p, g, m, v, NULL, 2u) != BM_OK) {
            a->fails++;
        }
    }
    return NULL;
}

static void test_cpu_concurrency(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].seed = 9000u + (uint64_t)i * 100u;
        args[i].fails = 0;
        pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "cpu tsan thread %d fails=%d", i,
              args[i].fails);
    }
}

// ---------------------------------------------------------------------------
// Hardware Tests (GPU, HETERO, AUTO, Private Buffers, Chaining, MPSGraph, TSan)
// ---------------------------------------------------------------------------

static id<MTLBuffer> mk_shared(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:bytes > 0u ? bytes : 16u
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> mk_private(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:bytes > 0u ? bytes : 16u
                            options:MTLResourceStorageModePrivate];
}

static void blit_copy(id<MTLCommandQueue> q, id<MTLBuffer> src, size_t soff,
                      id<MTLBuffer> dst, size_t doff, size_t len)
{
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:src
                 sourceOffset:soff
                     toBuffer:dst
            destinationOffset:doff
                         size:len];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

static void test_hw_xent_and_rmsnorm_and_swiglu(id<MTLDevice> dev,
                                                id<MTLCommandQueue> q)
{
    bm_gpu_train *g_eng = NULL, *h_eng = NULL, *a_eng = NULL, *c_eng = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_train_create((__bridge void *)dev, (__bridge void *)q,
                              BM_TRAIN_GPU, &g_eng, msg, sizeof msg) == BM_OK,
          "create gpu: %s", msg);
    CHECK(bm_gpu_train_create((__bridge void *)dev, (__bridge void *)q,
                              BM_TRAIN_HETERO, &h_eng, msg,
                              sizeof msg) == BM_OK,
          "create hetero: %s", msg);
    CHECK(bm_gpu_train_create((__bridge void *)dev, (__bridge void *)q,
                              BM_TRAIN_AUTO, &a_eng, msg, sizeof msg) == BM_OK,
          "create auto: %s", msg);
    CHECK(bm_gpu_train_create((__bridge void *)dev, (__bridge void *)q,
                              BM_TRAIN_CPU, &c_eng, msg, sizeof msg) == BM_OK,
          "create cpu: %s", msg);
    CHECK(bm_gpu_train_set_split(h_eng, 0.5f) == BM_OK, "set split 0.5");
    CHECK(bm_gpu_train_set_split(h_eng, NAN) == BM_ERR_ARG, "set split nan");
    CHECK(bm_gpu_train_set_split(h_eng, 1.0f) == BM_ERR_ARG, "set split 1.0");
    CHECK(bm_gpu_train_set_split(h_eng, -0.1f) == BM_ERR_ARG, "set split neg");
    CHECK(bm_gpu_train_set_split(h_eng, 0.0f) == BM_OK, "set split auto");

    // 1. Cross-Entropy GPU/HETERO/AUTO/CPU + large 128256 vocab + odd 257 + in-place
    const uint32_t x_rows[2] = {8u, 11u};
    const uint32_t x_voc[2] = {128256u, 257u};
    for (int ci = 0; ci < 2; ci++) {
        for (int dti = 0; dti < 2; dti++) {
            bm_train_dtype dt = dti ? BM_TRAIN_F16 : BM_TRAIN_F32;
            if (ci == 0 && dt == BM_TRAIN_F32) {
                continue;
            }
            bm_train_xent_desc xd = {
                x_rows[ci], x_voc[ci], -100, (ci == 1) ? 0.1f : 0.0f,
                0.25f,      dt,
            };
            size_t eb = bm_train_dtype_bytes(dt);
            size_t lb = (size_t)xd.rows * xd.vocab * eb;
            id<MTLBuffer> b_log = mk_shared(dev, lb);
            id<MTLBuffer> b_tgt = mk_shared(dev, xd.rows * sizeof(int32_t));
            id<MTLBuffer> b_loss = mk_shared(dev, xd.rows * sizeof(float));
            id<MTLBuffer> b_dl = mk_shared(dev, lb);
            fill_rand(b_log.contents, (size_t)xd.rows * xd.vocab, dt,
                      5001u + (uint64_t)ci * 10u + (uint64_t)dti, 2.5);
            int32_t *tg = (int32_t *)b_tgt.contents;
            for (uint32_t r = 0u; r < xd.rows; r++) {
                tg[r] = (r == 3u) ? -100 : (int32_t)((r * 131u + 7u) % xd.vocab);
            }
            double *l_ref = (double *)malloc(xd.rows * sizeof(double));
            double *dl_ref =
                (double *)malloc((size_t)xd.rows * xd.vocab * sizeof(double));
            bm_train_xent_summary s_ref, s_got;
            ref_xent(&xd, b_log.contents, tg, l_ref, dl_ref, &s_ref);

            bm_gpu_train *engs[3] = {g_eng, h_eng, a_eng};
            for (int ei = 0; ei < 3; ei++) {
                double gns = -1.0;
                CHECK(bm_gpu_train_xent(engs[ei], &xd, (__bridge void *)b_log,
                                        (__bridge void *)b_tgt,
                                        (__bridge void *)b_loss,
                                        (__bridge void *)b_dl, &s_got,
                                        &gns) == BM_OK,
                      "hw xent ci=%d dt=%d ei=%d", ci, dti, ei);
                check_array("hw_xent_loss", b_loss.contents, l_ref, xd.rows,
                            BM_TRAIN_F32, 2e-4, 2e-4);
                check_array("hw_xent_dl", b_dl.contents, dl_ref,
                            (size_t)xd.rows * xd.vocab, dt,
                            dt == BM_TRAIN_F16 ? 3e-3 : 5e-5,
                            dt == BM_TRAIN_F16 ? 3e-3 : 5e-5);
                CHECK(s_got.active_tokens == s_ref.active_tokens,
                      "hw xent active");
                CHECK(fabs((double)s_got.mean_loss - (double)s_ref.mean_loss) <
                          5e-4,
                      "hw xent mean");
            }
            // In-place dlogits == logits on GPU
            id<MTLBuffer> b_ip = mk_shared(dev, lb);
            memcpy(b_ip.contents, b_log.contents, lb);
            CHECK(bm_gpu_train_xent(g_eng, &xd, (__bridge void *)b_ip,
                                    (__bridge void *)b_tgt,
                                    (__bridge void *)b_loss,
                                    (__bridge void *)b_ip, NULL, NULL) == BM_OK,
                  "hw xent inplace");
            check_array("hw_xent_inplace", b_ip.contents, dl_ref,
                        (size_t)xd.rows * xd.vocab, dt,
                        dt == BM_TRAIN_F16 ? 3e-3 : 5e-5,
                        dt == BM_TRAIN_F16 ? 3e-3 : 5e-5);
            free(l_ref);
            free(dl_ref);
        }
    }

    // 2. RMSNorm Backward (4vec D=4096 & D=32768 F16, 1vec D=1024 F32, gen
    //    D=257 F16 + FP16 cancellation trap!)
    {
        const uint32_t dims[4] = {4096u, 1024u, 257u, 32768u};
        const uint32_t nrows[4] = {64u, 64u, 64u, 4u};
        const bm_train_dtype dts[4] = {BM_TRAIN_F16, BM_TRAIN_F32, BM_TRAIN_F16,
                                       BM_TRAIN_F16};
        for (int ci = 0; ci < 4; ci++) {
            uint32_t N = nrows[ci], D = dims[ci];
            bm_train_dtype dt = dts[ci];
            bm_train_rmsnorm_desc rd = {N, D, 1e-5f, dt};
            size_t eb = bm_train_dtype_bytes(dt);
            id<MTLBuffer> bx = mk_shared(dev, (size_t)N * D * eb);
            id<MTLBuffer> bw = mk_shared(dev, (size_t)D * eb);
            id<MTLBuffer> bdy = mk_shared(dev, (size_t)N * D * eb);
            id<MTLBuffer> bdx = mk_shared(dev, (size_t)N * D * eb);
            id<MTLBuffer> bdw = mk_shared(dev, (size_t)D * eb);
            fill_rand(bx.contents, (size_t)N * D, dt, 6100u + (uint64_t)ci, 1.5);
            fill_rand(bw.contents, D, dt, 6200u + (uint64_t)ci, 1.2);
            fill_rand(bdy.contents, (size_t)N * D, dt, 6300u + (uint64_t)ci, 1.0);
            if (ci == 0) {
                // Inject FP16 large-cancellation trap on col 0..7
                uint16_t *xp = (uint16_t *)bx.contents;
                uint16_t *yp = (uint16_t *)bdy.contents;
                for (uint32_t r = 0u; r < N; r++) {
                    xp[(size_t)r * D] = f32_to_f16(1.0f);
                    float g = (r < 62u) ? ((r & 1u) ? -80.0f : 80.0f) : 0.5f;
                    yp[(size_t)r * D] = f32_to_f16(g);
                }
            }
            double *dx_r = (double *)malloc((size_t)N * D * sizeof(double));
            double *dw_r = (double *)malloc((size_t)D * sizeof(double));
            ref_rmsnorm_bwd(&rd, bx.contents, bw.contents, bdy.contents, dx_r,
                            dw_r);
            bm_gpu_train *engs[2] = {g_eng, h_eng};
            for (int ei = 0; ei < 2; ei++) {
                CHECK(bm_gpu_train_rmsnorm_bwd(
                          engs[ei], &rd, (__bridge void *)bx,
                          (__bridge void *)bw, (__bridge void *)bdy,
                          (__bridge void *)bdx, (__bridge void *)bdw,
                          NULL) == BM_OK,
                      "hw rms ci=%d ei=%d", ci, ei);
                check_array("hw_rms_dx", bdx.contents, dx_r, (size_t)N * D, dt,
                            dt == BM_TRAIN_F16 ? 3e-3 : 5e-5,
                            dt == BM_TRAIN_F16 ? 3e-3 : 5e-5);
                check_array("hw_rms_dw", bdw.contents, dw_r, D, dt,
                            dt == BM_TRAIN_F16 ? 5e-3 : 5e-5,
                            dt == BM_TRAIN_F16 ? 3e-3 : 5e-5);
            }
            free(dx_r);
            free(dw_r);
        }
    }

    // 3. SwiGLU Backward (GPU + HETERO, F16/F32, odd size + in-place)
    for (int dti = 0; dti < 2; dti++) {
        bm_train_dtype dt = dti ? BM_TRAIN_F16 : BM_TRAIN_F32;
        uint64_t n = 16387u;
        bm_train_swiglu_desc sd = {n, dt};
        size_t bytes = (size_t)n * bm_train_dtype_bytes(dt);
        id<MTLBuffer> bg = mk_shared(dev, bytes);
        id<MTLBuffer> bu = mk_shared(dev, bytes);
        id<MTLBuffer> bdy = mk_shared(dev, bytes);
        id<MTLBuffer> bdg = mk_shared(dev, bytes);
        id<MTLBuffer> bdu = mk_shared(dev, bytes);
        fill_rand(bg.contents, n, dt, 7100u + (uint64_t)dti, 3.0);
        fill_rand(bu.contents, n, dt, 7200u + (uint64_t)dti, 2.0);
        fill_rand(bdy.contents, n, dt, 7300u + (uint64_t)dti, 1.5);
        double *dgr = (double *)malloc(n * sizeof(double));
        double *dur = (double *)malloc(n * sizeof(double));
        ref_swiglu_bwd(&sd, bg.contents, bu.contents, bdy.contents, dgr, dur);
        bm_gpu_train *engs[2] = {g_eng, h_eng};
        for (int ei = 0; ei < 2; ei++) {
            CHECK(bm_gpu_train_swiglu_bwd(engs[ei], &sd, (__bridge void *)bg,
                                          (__bridge void *)bu,
                                          (__bridge void *)bdy,
                                          (__bridge void *)bdg,
                                          (__bridge void *)bdu, NULL) == BM_OK,
                  "hw swiglu dt=%d ei=%d", dti, ei);
            check_array("hw_swiglu_dg", bdg.contents, dgr, n, dt,
                        dt == BM_TRAIN_F16 ? 3e-3 : 5e-5,
                        dt == BM_TRAIN_F16 ? 3e-3 : 5e-5);
            check_array("hw_swiglu_du", bdu.contents, dur, n, dt,
                        dt == BM_TRAIN_F16 ? 3e-3 : 5e-5,
                        dt == BM_TRAIN_F16 ? 3e-3 : 5e-5);
        }
        free(dgr);
        free(dur);
    }

    // 4. AdamW + Multi-Tensor + On-Device Composable Grad-Norm Clipping
    for (int dti = 0; dti < 2; dti++) {
        bm_train_dtype gdt = dti ? BM_TRAIN_F16 : BM_TRAIN_F32;
        uint64_t n = 32771u;
        bm_train_adamw_desc aw = {n,     5u,    1e-3f, 0.9f, 0.999f,
                                  1e-8f, 0.01f, 1.0f,  gdt};
        size_t fb = (size_t)n * sizeof(float);
        size_t gb = (size_t)n * bm_train_dtype_bytes(gdt);
        id<MTLBuffer> bp0 = mk_shared(dev, fb);
        id<MTLBuffer> bm0 = mk_shared(dev, fb);
        id<MTLBuffer> bv0 = mk_shared(dev, fb);
        id<MTLBuffer> bg = mk_shared(dev, gb);
        id<MTLBuffer> bp = mk_shared(dev, fb);
        id<MTLBuffer> bm = mk_shared(dev, fb);
        id<MTLBuffer> bv = mk_shared(dev, fb);
        id<MTLBuffer> bmf16 = dti ? mk_shared(dev, (size_t)n * 2u) : nil;
        id<MTLBuffer> bnorm = mk_shared(dev, sizeof(bm_train_grad_norm_out));
        fill_rand(bp0.contents, n, BM_TRAIN_F32, 8100u + (uint64_t)dti, 2.0);
        fill_rand(bm0.contents, n, BM_TRAIN_F32, 8200u + (uint64_t)dti, 0.5);
        fill_pos(bv0.contents, n, BM_TRAIN_F32, 8300u + (uint64_t)dti, 0.001, 0.4);
        fill_rand(bg.contents, n, gdt, 8400u + (uint64_t)dti, 1.5);

        double ss = 0.0;
        for (uint64_t i = 0u; i < n; i++) {
            double gv = load_d(bg.contents, i, gdt);
            ss += gv * gv;
        }
        double clip_ref = fmin(1.0, 2.0 / (sqrt(ss) + 1e-6));
        double *pr = (double *)malloc(n * sizeof(double));
        double *mr = (double *)malloc(n * sizeof(double));
        double *vr = (double *)malloc(n * sizeof(double));
        ref_adamw(&aw, (const float *)bp0.contents, bg.contents,
                  (const float *)bm0.contents, (const float *)bv0.contents,
                  clip_ref, pr, mr, vr);

        // Chain grad_norm_encode -> adamw_encode inside ONE command buffer!
        memcpy(bp.contents, bp0.contents, fb);
        memcpy(bm.contents, bm0.contents, fb);
        memcpy(bv.contents, bv0.contents, fb);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        bm_train_grad_gpu_tensor gt = {(__bridge void *)bg, 0u, n};
        CHECK(bm_gpu_train_grad_norm_encode(g_eng, (__bridge void *)cb, &gt, 1u,
                                            gdt, 2.0f, 1e-6f,
                                            (__bridge void *)bnorm, 0u) == BM_OK,
              "chain gnorm_encode");
        CHECK(bm_gpu_train_adamw_encode(
                  g_eng, (__bridge void *)cb, &aw, (__bridge void *)bp, 0u,
                  (__bridge void *)bg, 0u, (__bridge void *)bm, 0u,
                  (__bridge void *)bv, 0u, (__bridge void *)bmf16, 0u,
                  (__bridge void *)bnorm, sizeof(float)) == BM_OK,
              "chain adamw_encode");
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted, "chain cb status");
        check_array("hw_adamw_chain_p", bp.contents, pr, n, BM_TRAIN_F32, 5e-6,
                    5e-6);
        check_array("hw_adamw_chain_m", bm.contents, mr, n, BM_TRAIN_F32, 5e-6,
                    5e-6);
        check_array("hw_adamw_chain_v", bv.contents, vr, n, BM_TRAIN_F32, 5e-6,
                    5e-6);
        if (bmf16 != nil) {
            check_array("hw_adamw_chain_mf16", bmf16.contents, pr, n,
                        BM_TRAIN_F16, 2e-3, 2e-3);
        }

        // HETERO single-tensor + Multi-tensor AdamW (3 slices in ONE dispatch)
        ref_adamw(&aw, (const float *)bp0.contents, bg.contents,
                  (const float *)bm0.contents, (const float *)bv0.contents, 1.0,
                  pr, mr, vr);
        memcpy(bp.contents, bp0.contents, fb);
        memcpy(bm.contents, bm0.contents, fb);
        memcpy(bv.contents, bv0.contents, fb);
        CHECK(bm_gpu_train_adamw(h_eng, &aw, (__bridge void *)bp,
                                 (__bridge void *)bg, (__bridge void *)bm,
                                 (__bridge void *)bv, (__bridge void *)bmf16,
                                 NULL, NULL) == BM_OK,
              "hw adamw hetero");
        check_array("hw_adamw_hetero_p", bp.contents, pr, n, BM_TRAIN_F32, 5e-6,
                    5e-6);

        // Multi-tensor across 3 slices (with 4-byte aligned offsets!)
        memcpy(bp.contents, bp0.contents, fb);
        memcpy(bm.contents, bm0.contents, fb);
        memcpy(bv.contents, bv0.contents, fb);
        uint64_t s0 = 1000u, s1 = 15000u, s2 = n - s0 - s1;
        size_t geb = bm_train_dtype_bytes(gdt);
        bm_train_adamw_gpu_tensor mt[3] = {
            {(__bridge void *)bp, 0u, (__bridge void *)bg, 0u,
             (__bridge void *)bm, 0u, (__bridge void *)bv, 0u,
             (__bridge void *)bmf16, 0u, s0},
            {(__bridge void *)bp, s0 * 4u, (__bridge void *)bg, s0 * geb,
             (__bridge void *)bm, s0 * 4u, (__bridge void *)bv, s0 * 4u,
             (__bridge void *)bmf16, dti ? s0 * 2u : 0u, s1},
            {(__bridge void *)bp, (s0 + s1) * 4u, (__bridge void *)bg,
             (s0 + s1) * geb, (__bridge void *)bm, (s0 + s1) * 4u,
             (__bridge void *)bv, (s0 + s1) * 4u, (__bridge void *)bmf16,
             dti ? (s0 + s1) * 2u : 0u, s2},
        };
        CHECK(bm_gpu_train_adamw_multi(g_eng, &aw, mt, 3u, NULL, NULL) == BM_OK,
              "hw adamw multi");
        check_array("hw_adamw_multi_p", bp.contents, pr, n, BM_TRAIN_F32, 5e-6,
                    5e-6);
        check_array("hw_adamw_multi_m", bm.contents, mr, n, BM_TRAIN_F32, 5e-6,
                    5e-6);
        check_array("hw_adamw_multi_v", bv.contents, vr, n, BM_TRAIN_F32, 5e-6,
                    5e-6);
        free(pr);
        free(mr);
        free(vr);
    }

    bm_gpu_train_free(g_eng);
    bm_gpu_train_free(h_eng);
    bm_gpu_train_free(a_eng);
    bm_gpu_train_free(c_eng);
}

static void test_hw_sdpa_bwd(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_train *g_eng = NULL, *h_eng = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_train_create((__bridge void *)dev, (__bridge void *)q,
                              BM_TRAIN_GPU, &g_eng, msg, sizeof msg) == BM_OK,
          "sdpa create gpu: %s", msg);
    CHECK(bm_gpu_train_create((__bridge void *)dev, (__bridge void *)q,
                              BM_TRAIN_HETERO, &h_eng, msg,
                              sizeof msg) == BM_OK,
          "sdpa create hetero: %s", msg);

    typedef struct sdpa_case {
        uint32_t B, Hq, Hkv, Nq, Nkv, D;
        int causal;
        bm_train_dtype dt;
    } sdpa_case;
    const sdpa_case cases[] = {
        {1u, 2u, 2u, 32u, 32u, 64u, 0, BM_TRAIN_F16},
        {1u, 2u, 2u, 64u, 64u, 128u, 1, BM_TRAIN_F16},
        {2u, 4u, 2u, 37u, 53u, 64u, 1, BM_TRAIN_F16},  // ragged + causal + GQA
        {1u, 4u, 2u, 49u, 49u, 128u, 1, BM_TRAIN_F16}, // ragged D=128 + GQA
        {1u, 2u, 2u, 35u, 41u, 64u, 0, BM_TRAIN_F32},
        {1u, 4u, 2u, 33u, 33u, 128u, 1, BM_TRAIN_F32}, // F32 D=128 DK_K_IN_SMEM
    };
    size_t n_cases = sizeof cases / sizeof cases[0];
    for (size_t ci = 0u; ci < n_cases; ci++) {
        sdpa_case sc = cases[ci];
        bm_train_sdpa_desc d = {
            sc.B,   sc.Hq,  sc.Hkv, sc.Nq, sc.Nkv,
            sc.D,   1.0f / sqrtf((float)sc.D),
            sc.causal, sc.dt,
        };
        size_t eb = bm_train_dtype_bytes(sc.dt);
        size_t qn = (size_t)sc.B * sc.Hq * sc.Nq * sc.D;
        size_t kvn = (size_t)sc.B * sc.Hkv * sc.Nkv * sc.D;
        size_t lsen = (size_t)sc.B * sc.Hq * sc.Nq;
        id<MTLBuffer> bq = mk_shared(dev, qn * eb);
        id<MTLBuffer> bk = mk_shared(dev, kvn * eb);
        id<MTLBuffer> bv = mk_shared(dev, kvn * eb);
        id<MTLBuffer> bo = mk_shared(dev, qn * eb);
        id<MTLBuffer> bdo = mk_shared(dev, qn * eb);
        id<MTLBuffer> blse = mk_shared(dev, lsen * sizeof(float));
        id<MTLBuffer> bdq = mk_shared(dev, qn * eb);
        id<MTLBuffer> bdk = mk_shared(dev, kvn * eb);
        id<MTLBuffer> bdv = mk_shared(dev, kvn * eb);
        fill_rand(bq.contents, qn, sc.dt, 9100u + ci * 10u, 0.9);
        fill_rand(bk.contents, kvn, sc.dt, 9101u + ci * 10u, 0.9);
        fill_rand(bv.contents, kvn, sc.dt, 9102u + ci * 10u, 0.9);
        fill_rand(bdo.contents, qn, sc.dt, 9103u + ci * 10u, 0.9);

        double *o_r = (double *)malloc(qn * sizeof(double));
        double *lse_r = (double *)malloc(lsen * sizeof(double));
        double *dq_r = (double *)malloc(qn * sizeof(double));
        double *dk_r = (double *)malloc(kvn * sizeof(double));
        double *dv_r = (double *)malloc(kvn * sizeof(double));
        ref_sdpa_fwd_bwd(&d, bq.contents, bk.contents, bv.contents,
                         bdo.contents, o_r, lse_r, dq_r, dk_r, dv_r);

        bm_train_sdpa_bwd_gpu_bufs bufs = {
            (__bridge void *)bq,   0u, (__bridge void *)bk,  0u,
            (__bridge void *)bv,   0u, (__bridge void *)bo,  0u,
            (__bridge void *)bdo,  0u, (__bridge void *)blse, 0u,
            (__bridge void *)bdq,  0u, (__bridge void *)bdk, 0u,
            (__bridge void *)bdv,  0u,
        };
        bm_gpu_train *engs[2] = {g_eng, h_eng};
        double atol = sc.dt == BM_TRAIN_F16 ? 4e-3 : 5e-5;
        double rtol = sc.dt == BM_TRAIN_F16 ? 4e-3 : 5e-5;
        for (int ei = 0; ei < 2; ei++) {
            CHECK(bm_gpu_train_sdpa_fwd_lse(
                      engs[ei], &d, (__bridge void *)bq, (__bridge void *)bk,
                      (__bridge void *)bv, (__bridge void *)bo,
                      (__bridge void *)blse, NULL) == BM_OK,
                  "hw sdpa fwd ci=%zu ei=%d", ci, ei);
            check_array("hw_sdpa_o", bo.contents, o_r, qn, sc.dt, atol, rtol);
            check_array("hw_sdpa_lse", blse.contents, lse_r, lsen, BM_TRAIN_F32,
                        2e-4, 2e-4);

            CHECK(bm_gpu_train_sdpa_bwd(engs[ei], &d, &bufs, NULL) == BM_OK,
                  "hw sdpa bwd ci=%zu ei=%d", ci, ei);
            check_array("hw_sdpa_dq", bdq.contents, dq_r, qn, sc.dt, atol,
                        rtol);
            check_array("hw_sdpa_dk", bdk.contents, dk_r, kvn, sc.dt, atol,
                        rtol);
            check_array("hw_sdpa_dv", bdv.contents, dv_r, kvn, sc.dt, atol,
                        rtol);
        }
        free(o_r);
        free(lse_r);
        free(dq_r);
        free(dk_r);
        free(dv_r);
    }

    // FP16 large-cancellation trap on FlashAttention-2 Backward (proves strict
    // float32 P and dS intermediates — half-precision P/dS would fail wildly!)
    {
        bm_train_sdpa_desc d = {
            1u, 1u, 1u, 32u, 32u, 64u, 1.0f / 8.0f, 0, BM_TRAIN_F16,
        };
        size_t n = 32u * 64u;
        id<MTLBuffer> bq = mk_shared(dev, n * 2u);
        id<MTLBuffer> bk = mk_shared(dev, n * 2u);
        id<MTLBuffer> bv = mk_shared(dev, n * 2u);
        id<MTLBuffer> bo = mk_shared(dev, n * 2u);
        id<MTLBuffer> bdo = mk_shared(dev, n * 2u);
        id<MTLBuffer> blse = mk_shared(dev, 32u * 4u);
        id<MTLBuffer> bdq = mk_shared(dev, n * 2u);
        id<MTLBuffer> bdk = mk_shared(dev, n * 2u);
        id<MTLBuffer> bdv = mk_shared(dev, n * 2u);
        uint16_t *qp = (uint16_t *)bq.contents;
        uint16_t *kp = (uint16_t *)bk.contents;
        uint16_t *vp = (uint16_t *)bv.contents;
        uint16_t *dop = (uint16_t *)bdo.contents;
        for (uint32_t r = 0u; r < 32u; r++) {
            for (uint32_t c = 0u; c < 64u; c++) {
                // Non-power-of-two uniform scores -> P_ij = 1/32 or slight tilt
                qp[r * 64u + c] = f32_to_f16((c == 0u) ? 0.3f : 0.0f);
                kp[r * 64u + c] =
                    f32_to_f16((c == 0u) ? ((r & 1u) ? 0.5f : -0.25f) : 0.0f);
                vp[r * 64u + c] = f32_to_f16(0.25f);
                // Alternating +-64 cancellation across query rows in dO!
                float g = (r < 30u) ? ((r & 1u) ? -64.0f : 64.0f) : 1.0f;
                dop[r * 64u + c] = f32_to_f16(g);
            }
        }
        double *o_r = (double *)malloc(n * sizeof(double));
        double *lse_r = (double *)malloc(32u * sizeof(double));
        double *dq_r = (double *)malloc(n * sizeof(double));
        double *dk_r = (double *)malloc(n * sizeof(double));
        double *dv_r = (double *)malloc(n * sizeof(double));
        ref_sdpa_fwd_bwd(&d, bq.contents, bk.contents, bv.contents,
                         bdo.contents, o_r, lse_r, dq_r, dk_r, dv_r);
        CHECK(bm_gpu_train_sdpa_fwd_lse(
                  g_eng, &d, (__bridge void *)bq, (__bridge void *)bk,
                  (__bridge void *)bv, (__bridge void *)bo,
                  (__bridge void *)blse, NULL) == BM_OK,
              "cancel sdpa fwd");
        bm_train_sdpa_bwd_gpu_bufs bufs = {
            (__bridge void *)bq,   0u, (__bridge void *)bk,  0u,
            (__bridge void *)bv,   0u, (__bridge void *)bo,  0u,
            (__bridge void *)bdo,  0u, (__bridge void *)blse, 0u,
            (__bridge void *)bdq,  0u, (__bridge void *)bdk, 0u,
            (__bridge void *)bdv,  0u,
        };
        CHECK(bm_gpu_train_sdpa_bwd(g_eng, &d, &bufs, NULL) == BM_OK,
              "cancel sdpa bwd");
        check_array("cancel_sdpa_dv", bdv.contents, dv_r, n, BM_TRAIN_F16, 4e-3,
                    4e-3);
        check_array("cancel_sdpa_dk", bdk.contents, dk_r, n, BM_TRAIN_F16, 4e-3,
                    4e-3);
        check_array("cancel_sdpa_dq", bdq.contents, dq_r, n, BM_TRAIN_F16, 4e-3,
                    4e-3);
        free(o_r);
        free(lse_r);
        free(dq_r);
        free(dk_r);
        free(dv_r);
    }

    bm_gpu_train_free(g_eng);
    bm_gpu_train_free(h_eng);
}

static void test_hw_offsets_chaining_and_private(id<MTLDevice> dev,
                                                 id<MTLCommandQueue> q)
{
    bm_gpu_train *g_eng = NULL, *h_eng = NULL, *a_eng = NULL, *c_eng = NULL;
    CHECK(bm_gpu_train_create((__bridge void *)dev, (__bridge void *)q,
                              BM_TRAIN_GPU, &g_eng, NULL, 0u) == BM_OK,
          "priv create gpu");
    CHECK(bm_gpu_train_create((__bridge void *)dev, (__bridge void *)q,
                              BM_TRAIN_HETERO, &h_eng, NULL, 0u) == BM_OK,
          "priv create hetero");
    CHECK(bm_gpu_train_create((__bridge void *)dev, (__bridge void *)q,
                              BM_TRAIN_AUTO, &a_eng, NULL, 0u) == BM_OK,
          "priv create auto");
    CHECK(bm_gpu_train_create((__bridge void *)dev, (__bridge void *)q,
                              BM_TRAIN_CPU, &c_eng, NULL, 0u) == BM_OK,
          "priv create cpu");

    // 1. Non-zero 4-byte-aligned offset + 0xA5 guard canaries across a single-CB
    //    chain of xent -> rmsnorm_bwd -> swiglu_bwd -> sdpa_fwd_lse -> sdpa_bwd
    //    -> grad_norm -> adamw!
    {
        const size_t off = 68u; // 4-byte aligned, NOT 16-byte aligned!
        const size_t post = 64u;
        bm_train_xent_desc xd = {4u, 32u, -100, 0.0f, 0.5f, BM_TRAIN_F16};
        size_t xb = 4u * 32u * 2u;
        id<MTLBuffer> x_in = mk_shared(dev, off + xb + post);
        id<MTLBuffer> x_tg = mk_shared(dev, off + 4u * 4u + post);
        id<MTLBuffer> x_ls = mk_shared(dev, off + 4u * 4u + post);
        id<MTLBuffer> x_dl = mk_shared(dev, off + xb + post);
        memset(x_ls.contents, 0xA5, x_ls.length);
        memset(x_dl.contents, 0xA5, x_dl.length);
        fill_rand((uint8_t *)x_in.contents + off, 128u, BM_TRAIN_F16, 123u, 2.0);
        int32_t *tgp = (int32_t *)((uint8_t *)x_tg.contents + off);
        tgp[0] = 1;
        tgp[1] = 15;
        tgp[2] = -100;
        tgp[3] = 31;

        bm_train_rmsnorm_desc rd = {4u, 32u, 1e-5f, BM_TRAIN_F16};
        id<MTLBuffer> r_w = mk_shared(dev, off + 32u * 2u + post);
        id<MTLBuffer> r_dx = mk_shared(dev, off + xb + post);
        id<MTLBuffer> r_dw = mk_shared(dev, off + 32u * 2u + post);
        memset(r_dx.contents, 0xA5, r_dx.length);
        memset(r_dw.contents, 0xA5, r_dw.length);
        fill_rand((uint8_t *)r_w.contents + off, 32u, BM_TRAIN_F16, 124u, 1.0);

        bm_train_swiglu_desc swd = {128u, BM_TRAIN_F16};
        id<MTLBuffer> s_u = mk_shared(dev, off + xb + post);
        id<MTLBuffer> s_dg = mk_shared(dev, off + xb + post);
        id<MTLBuffer> s_du = mk_shared(dev, off + xb + post);
        memset(s_dg.contents, 0xA5, s_dg.length);
        memset(s_du.contents, 0xA5, s_du.length);
        fill_rand((uint8_t *)s_u.contents + off, 128u, BM_TRAIN_F16, 125u, 1.0);

        bm_train_sdpa_desc ad = {
            1u, 2u, 1u, 16u, 16u, 64u, 0.125f, 1, BM_TRAIN_F16,
        };
        size_t q_b = 2u * 16u * 64u * 2u, kv_b = 1u * 16u * 64u * 2u;
        size_t lse_b = 2u * 16u * 4u;
        id<MTLBuffer> aq = mk_shared(dev, off + q_b + post);
        id<MTLBuffer> ak = mk_shared(dev, off + kv_b + post);
        id<MTLBuffer> av = mk_shared(dev, off + kv_b + post);
        id<MTLBuffer> ao = mk_shared(dev, off + q_b + post);
        id<MTLBuffer> ado = mk_shared(dev, off + q_b + post);
        id<MTLBuffer> alse = mk_shared(dev, off + lse_b + post);
        id<MTLBuffer> adq = mk_shared(dev, off + q_b + post);
        id<MTLBuffer> adk = mk_shared(dev, off + kv_b + post);
        id<MTLBuffer> adv = mk_shared(dev, off + kv_b + post);
        memset(ao.contents, 0xA5, ao.length);
        memset(alse.contents, 0xA5, alse.length);
        memset(adq.contents, 0xA5, adq.length);
        memset(adk.contents, 0xA5, adk.length);
        memset(adv.contents, 0xA5, adv.length);
        fill_rand((uint8_t *)aq.contents + off, 2048u, BM_TRAIN_F16, 126u, 0.8);
        fill_rand((uint8_t *)ak.contents + off, 1024u, BM_TRAIN_F16, 127u, 0.8);
        fill_rand((uint8_t *)av.contents + off, 1024u, BM_TRAIN_F16, 128u, 0.8);
        fill_rand((uint8_t *)ado.contents + off, 2048u, BM_TRAIN_F16, 129u, 0.8);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_train_xent_encode(g_eng, (__bridge void *)cb, &xd,
                                       (__bridge void *)x_in, off,
                                       (__bridge void *)x_tg, off,
                                       (__bridge void *)x_ls, off,
                                       (__bridge void *)x_dl, off, NULL,
                                       0u) == BM_OK,
              "offset xent");
        CHECK(bm_gpu_train_rmsnorm_bwd_encode(
                  g_eng, (__bridge void *)cb, &rd, (__bridge void *)x_in, off,
                  (__bridge void *)r_w, off, (__bridge void *)x_dl, off,
                  (__bridge void *)r_dx, off, (__bridge void *)r_dw,
                  off) == BM_OK,
              "offset rms");
        CHECK(bm_gpu_train_swiglu_bwd_encode(
                  g_eng, (__bridge void *)cb, &swd, (__bridge void *)x_in, off,
                  (__bridge void *)s_u, off, (__bridge void *)r_dx, off,
                  (__bridge void *)s_dg, off, (__bridge void *)s_du,
                  off) == BM_OK,
              "offset swiglu");
        CHECK(bm_gpu_train_sdpa_fwd_lse_encode(
                  g_eng, (__bridge void *)cb, &ad, (__bridge void *)aq, off,
                  (__bridge void *)ak, off, (__bridge void *)av, off,
                  (__bridge void *)ao, off, (__bridge void *)alse,
                  off) == BM_OK,
              "offset sdpa fwd");
        bm_train_sdpa_bwd_gpu_bufs abufs = {
            (__bridge void *)aq,   off, (__bridge void *)ak,   off,
            (__bridge void *)av,   off, (__bridge void *)ao,   off,
            (__bridge void *)ado,  off, (__bridge void *)alse, off,
            (__bridge void *)adq,  off, (__bridge void *)adk,  off,
            (__bridge void *)adv,  off,
        };
        CHECK(bm_gpu_train_sdpa_bwd_encode(g_eng, (__bridge void *)cb, &ad,
                                           &abufs) == BM_OK,
              "offset sdpa bwd");
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted, "offset chain ok");
        CHECK(check_guard(x_ls.contents, off, 16u, post), "x_ls guard");
        CHECK(check_guard(x_dl.contents, off, xb, post), "x_dl guard");
        CHECK(check_guard(r_dx.contents, off, xb, post), "r_dx guard");
        CHECK(check_guard(r_dw.contents, off, 64u, post), "r_dw guard");
        CHECK(check_guard(s_dg.contents, off, xb, post), "s_dg guard");
        CHECK(check_guard(s_du.contents, off, xb, post), "s_du guard");
        CHECK(check_guard(ao.contents, off, q_b, post), "ao guard");
        CHECK(check_guard(alse.contents, off, lse_b, post), "alse guard");
        CHECK(check_guard(adq.contents, off, q_b, post), "adq guard");
        CHECK(check_guard(adk.contents, off, kv_b, post), "adk guard");
        CHECK(check_guard(adv.contents, off, kv_b, post), "adv guard");

        // Unaligned offset (off = 2) must be rejected with BM_ERR_ARG!
        id<MTLCommandBuffer> cb2 = [q commandBuffer];
        CHECK(bm_gpu_train_xent_encode(g_eng, (__bridge void *)cb2, &xd,
                                       (__bridge void *)x_in, 2u,
                                       (__bridge void *)x_tg, 0u,
                                       (__bridge void *)x_ls, 0u,
                                       (__bridge void *)x_dl, 0u, NULL,
                                       0u) == BM_ERR_ARG,
              "unaligned offset rejected");
    }

    // 2. Strict MTLStorageModePrivate rejection on EVERY active slot in CPU &
    //    HETERO modes, and clean acceptance in GPU & AUTO modes!
    {
        // AdamW 4 active slots (plus optional clip_scale)
        bm_train_adamw_desc aw = {256u,  2u,    1e-3f, 0.9f,        0.999f,
                                  1e-8f, 0.01f, 1.0f,  BM_TRAIN_F32};
        id<MTLBuffer> sh[5], pr[5];
        for (int i = 0; i < 5; i++) {
            sh[i] = mk_shared(dev, 256u * 4u);
            pr[i] = mk_private(dev, 256u * 4u);
        }
        fill_rand(sh[0].contents, 256u, BM_TRAIN_F32, 41u, 1.0);
        fill_rand(sh[1].contents, 256u, BM_TRAIN_F32, 42u, 1.0);
        memset(sh[2].contents, 0, 256u * 4u);
        memset(sh[3].contents, 0, 256u * 4u);
        ((float *)sh[4].contents)[0] = 1.0f;
        for (int i = 0; i < 5; i++) {
            blit_copy(q, sh[i], 0u, pr[i], 0u, 256u * 4u);
        }
        for (int slot = 0; slot < 5; slot++) {
            void *b[5];
            for (int i = 0; i < 5; i++) {
                b[i] = (__bridge void *)(i == slot ? pr[i] : sh[i]);
            }
            CHECK(bm_gpu_train_adamw(c_eng, &aw, b[0], b[1], b[2], b[3], NULL,
                                     b[4], NULL) == BM_ERR_ARG,
                  "cpu adamw reject priv slot=%d", slot);
            CHECK(bm_gpu_train_adamw(h_eng, &aw, b[0], b[1], b[2], b[3], NULL,
                                     b[4], NULL) == BM_ERR_ARG,
                  "hetero adamw reject priv slot=%d", slot);
        }
        // All-private succeeds in GPU and AUTO modes and matches double ref!
        double p_ref[256], m_ref[256], v_ref[256];
        ref_adamw(&aw, (const float *)sh[0].contents, sh[1].contents,
                  (const float *)sh[2].contents, (const float *)sh[3].contents,
                  1.0, p_ref, m_ref, v_ref);
        CHECK(bm_gpu_train_adamw(a_eng, &aw, (__bridge void *)pr[0],
                                 (__bridge void *)pr[1], (__bridge void *)pr[2],
                                 (__bridge void *)pr[3], NULL,
                                 (__bridge void *)pr[4], NULL) == BM_OK,
              "auto adamw all-private");
        id<MTLBuffer> back = mk_shared(dev, 256u * 4u);
        blit_copy(q, pr[0], 0u, back, 0u, 256u * 4u);
        check_array("priv_adamw_p", back.contents, p_ref, 256u, BM_TRAIN_F32,
                    5e-6, 5e-6);

        // SDPA backward: reject private on ALL 9 buffer slots in CPU/HETERO
        bm_train_sdpa_desc sd = {
            1u, 2u, 2u, 16u, 16u, 64u, 0.125f, 1, BM_TRAIN_F16,
        };
        size_t sb = 2u * 16u * 64u * 2u;
        id<MTLBuffer> ssh[9], spr[9];
        for (int i = 0; i < 9; i++) {
            ssh[i] = mk_shared(dev, sb);
            spr[i] = mk_private(dev, sb);
        }
        for (int slot = 0; slot < 9; slot++) {
            bm_train_sdpa_bwd_gpu_bufs bb = {
                (__bridge void *)(slot == 0 ? spr[0] : ssh[0]), 0u,
                (__bridge void *)(slot == 1 ? spr[1] : ssh[1]), 0u,
                (__bridge void *)(slot == 2 ? spr[2] : ssh[2]), 0u,
                (__bridge void *)(slot == 3 ? spr[3] : ssh[3]), 0u,
                (__bridge void *)(slot == 4 ? spr[4] : ssh[4]), 0u,
                (__bridge void *)(slot == 5 ? spr[5] : ssh[5]), 0u,
                (__bridge void *)(slot == 6 ? spr[6] : ssh[6]), 0u,
                (__bridge void *)(slot == 7 ? spr[7] : ssh[7]), 0u,
                (__bridge void *)(slot == 8 ? spr[8] : ssh[8]), 0u,
            };
            CHECK(bm_gpu_train_sdpa_bwd(c_eng, &sd, &bb, NULL) == BM_ERR_ARG,
                  "cpu sdpa reject priv slot=%d", slot);
            CHECK(bm_gpu_train_sdpa_bwd(h_eng, &sd, &bb, NULL) == BM_ERR_ARG,
                  "hetero sdpa reject priv slot=%d", slot);
        }
        bm_train_sdpa_bwd_gpu_bufs allp = {
            (__bridge void *)spr[0], 0u, (__bridge void *)spr[1], 0u,
            (__bridge void *)spr[2], 0u, (__bridge void *)spr[3], 0u,
            (__bridge void *)spr[4], 0u, (__bridge void *)spr[5], 0u,
            (__bridge void *)spr[6], 0u, (__bridge void *)spr[7], 0u,
            (__bridge void *)spr[8], 0u,
        };
        CHECK(bm_gpu_train_sdpa_bwd(g_eng, &sd, &allp, NULL) == BM_OK,
              "gpu sdpa all-private");
        CHECK(bm_gpu_train_sdpa_bwd(a_eng, &sd, &allp, NULL) == BM_OK,
              "auto sdpa all-private");

        // Xent / RMSNorm / SwiGLU private rejection in CPU & HETERO
        bm_train_xent_desc xd = {4u, 32u, -100, 0.0f, 1.0f, BM_TRAIN_F16};
        CHECK(bm_gpu_train_xent(h_eng, &xd, (__bridge void *)spr[0],
                                (__bridge void *)ssh[1], (__bridge void *)ssh[2],
                                (__bridge void *)ssh[3], NULL,
                                NULL) == BM_ERR_ARG,
              "hetero xent priv logits");
        CHECK(bm_gpu_train_xent(c_eng, &xd, (__bridge void *)ssh[0],
                                (__bridge void *)spr[1], (__bridge void *)ssh[2],
                                (__bridge void *)ssh[3], NULL,
                                NULL) == BM_ERR_ARG,
              "cpu xent priv targets");
        bm_train_rmsnorm_desc rd = {4u, 32u, 1e-5f, BM_TRAIN_F16};
        CHECK(bm_gpu_train_rmsnorm_bwd(
                  h_eng, &rd, (__bridge void *)ssh[0], (__bridge void *)ssh[1],
                  (__bridge void *)ssh[2], (__bridge void *)ssh[3],
                  (__bridge void *)spr[4], NULL) == BM_ERR_ARG,
              "hetero rms priv dw");
        bm_train_swiglu_desc sw = {64u, BM_TRAIN_F16};
        CHECK(bm_gpu_train_swiglu_bwd(
                  h_eng, &sw, (__bridge void *)ssh[0], (__bridge void *)ssh[1],
                  (__bridge void *)ssh[2], (__bridge void *)spr[3],
                  (__bridge void *)ssh[4], NULL) == BM_ERR_ARG,
              "hetero swiglu priv dg");
    }

    bm_gpu_train_free(g_eng);
    bm_gpu_train_free(h_eng);
    bm_gpu_train_free(a_eng);
    bm_gpu_train_free(c_eng);
}

static void test_hw_mpsgraph_autograd_parity(id<MTLDevice> dev,
                                             id<MTLCommandQueue> q)
{
    @autoreleasepool {
        bm_gpu_train *eng = NULL;
        CHECK(bm_gpu_train_create((__bridge void *)dev, (__bridge void *)q,
                                  BM_TRAIN_GPU, &eng, NULL, 0u) == BM_OK,
              "mpsg create");

        // 1. MPSGraph autograd SwiGLU backward parity
        {
            uint32_t N = 256u;
            bm_train_swiglu_desc sd = {N, BM_TRAIN_F16};
            id<MTLBuffer> bg = mk_shared(dev, N * 2u);
            id<MTLBuffer> bu = mk_shared(dev, N * 2u);
            id<MTLBuffer> bdy = mk_shared(dev, N * 2u);
            id<MTLBuffer> bdg = mk_shared(dev, N * 2u);
            id<MTLBuffer> bdu = mk_shared(dev, N * 2u);
            id<MTLBuffer> mdg = mk_shared(dev, N * 2u);
            id<MTLBuffer> mdu = mk_shared(dev, N * 2u);
            fill_rand(bg.contents, N, BM_TRAIN_F16, 4401u, 2.0);
            fill_rand(bu.contents, N, BM_TRAIN_F16, 4402u, 1.5);
            fill_rand(bdy.contents, N, BM_TRAIN_F16, 4403u, 1.0);
            CHECK(bm_gpu_train_swiglu_bwd(eng, &sd, (__bridge void *)bg,
                                          (__bridge void *)bu,
                                          (__bridge void *)bdy,
                                          (__bridge void *)bdg,
                                          (__bridge void *)bdu, NULL) == BM_OK,
                  "mpsg ours swiglu");

            MPSGraph *g = [MPSGraph new];
            MPSGraphTensor *tg = [g placeholderWithShape:@[ @(N) ]
                                                dataType:MPSDataTypeFloat16
                                                    name:nil];
            MPSGraphTensor *tu = [g placeholderWithShape:@[ @(N) ]
                                                dataType:MPSDataTypeFloat16
                                                    name:nil];
            MPSGraphTensor *tdy = [g placeholderWithShape:@[ @(N) ]
                                                 dataType:MPSDataTypeFloat16
                                                     name:nil];
            MPSGraphTensor *gf = [g castTensor:tg toType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *uf = [g castTensor:tu toType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *dyf = [g castTensor:tdy toType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *silu =
                [g multiplicationWithPrimaryTensor:gf
                                   secondaryTensor:[g sigmoidWithTensor:gf name:nil]
                                              name:nil];
            MPSGraphTensor *y = [g multiplicationWithPrimaryTensor:silu
                                                   secondaryTensor:uf
                                                              name:nil];
            MPSGraphTensor *loss = [g
                reductionSumWithTensor:[g multiplicationWithPrimaryTensor:y
                                                          secondaryTensor:dyf
                                                                     name:nil]
                                  axis:0
                                  name:nil];
            NSDictionary<MPSGraphTensor *, MPSGraphTensor *> *grads =
                [g gradientForPrimaryTensor:loss
                                withTensors:@[ gf, uf ]
                                       name:nil];
            MPSGraphTensor *og = [g castTensor:grads[gf]
                                        toType:MPSDataTypeFloat16
                                          name:nil];
            MPSGraphTensor *ou = [g castTensor:grads[uf]
                                        toType:MPSDataTypeFloat16
                                          name:nil];
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:q];
            [g encodeToCommandBuffer:mcb
                               feeds:@{
                                   tg : [[MPSGraphTensorData alloc]
                                       initWithMTLBuffer:bg
                                                   shape:@[ @(N) ]
                                                dataType:MPSDataTypeFloat16],
                                   tu : [[MPSGraphTensorData alloc]
                                       initWithMTLBuffer:bu
                                                   shape:@[ @(N) ]
                                                dataType:MPSDataTypeFloat16],
                                   tdy : [[MPSGraphTensorData alloc]
                                       initWithMTLBuffer:bdy
                                                   shape:@[ @(N) ]
                                                dataType:MPSDataTypeFloat16],
                               }
                    targetOperations:nil
                   resultsDictionary:@{
                       og : [[MPSGraphTensorData alloc]
                           initWithMTLBuffer:mdg
                                       shape:@[ @(N) ]
                                    dataType:MPSDataTypeFloat16],
                       ou : [[MPSGraphTensorData alloc]
                           initWithMTLBuffer:mdu
                                       shape:@[ @(N) ]
                                    dataType:MPSDataTypeFloat16],
                   }
                 executionDescriptor:nil];
            [mcb commit];
            [mcb waitUntilCompleted];
            double max_d = 0.0;
            for (uint32_t i = 0u; i < N; i++) {
                double e1 = fabs(load_d(bdg.contents, i, BM_TRAIN_F16) -
                                 load_d(mdg.contents, i, BM_TRAIN_F16));
                double e2 = fabs(load_d(bdu.contents, i, BM_TRAIN_F16) -
                                 load_d(mdu.contents, i, BM_TRAIN_F16));
                if (e1 > max_d) max_d = e1;
                if (e2 > max_d) max_d = e2;
            }
            CHECK(max_d < 3e-3, "mpsgraph swiglu autograd parity max_d=%g",
                  max_d);
        }

        // 2. MPSGraph autograd Causal SDPA backward parity
        {
            uint32_t H = 2u, N = 32u, D = 64u;
            bm_train_sdpa_desc ad = {
                1u, H, H, N, N, D, 1.0f / 8.0f, 1, BM_TRAIN_F16,
            };
            size_t tot = (size_t)H * N * D;
            id<MTLBuffer> bq = mk_shared(dev, tot * 2u);
            id<MTLBuffer> bk = mk_shared(dev, tot * 2u);
            id<MTLBuffer> bv = mk_shared(dev, tot * 2u);
            id<MTLBuffer> bo = mk_shared(dev, tot * 2u);
            id<MTLBuffer> bdo = mk_shared(dev, tot * 2u);
            id<MTLBuffer> blse = mk_shared(dev, (size_t)H * N * 4u);
            id<MTLBuffer> bdq = mk_shared(dev, tot * 2u);
            id<MTLBuffer> bdk = mk_shared(dev, tot * 2u);
            id<MTLBuffer> bdv = mk_shared(dev, tot * 2u);
            id<MTLBuffer> mdq = mk_shared(dev, tot * 2u);
            id<MTLBuffer> mdk = mk_shared(dev, tot * 2u);
            id<MTLBuffer> mdv = mk_shared(dev, tot * 2u);
            fill_rand(bq.contents, tot, BM_TRAIN_F16, 4501u, 0.7);
            fill_rand(bk.contents, tot, BM_TRAIN_F16, 4502u, 0.7);
            fill_rand(bv.contents, tot, BM_TRAIN_F16, 4503u, 0.7);
            fill_rand(bdo.contents, tot, BM_TRAIN_F16, 4504u, 0.7);

            CHECK(bm_gpu_train_sdpa_fwd_lse(
                      eng, &ad, (__bridge void *)bq, (__bridge void *)bk,
                      (__bridge void *)bv, (__bridge void *)bo,
                      (__bridge void *)blse, NULL) == BM_OK,
                  "mpsg sdpa ours fwd");
            bm_train_sdpa_bwd_gpu_bufs ab = {
                (__bridge void *)bq,   0u, (__bridge void *)bk,   0u,
                (__bridge void *)bv,   0u, (__bridge void *)bo,   0u,
                (__bridge void *)bdo,  0u, (__bridge void *)blse, 0u,
                (__bridge void *)bdq,  0u, (__bridge void *)bdk,  0u,
                (__bridge void *)bdv,  0u,
            };
            CHECK(bm_gpu_train_sdpa_bwd(eng, &ad, &ab, NULL) == BM_OK,
                  "mpsg sdpa ours bwd");

            MPSGraph *g = [MPSGraph new];
            NSArray *shp = @[ @(1), @(H), @(N), @(D) ];
            MPSGraphTensor *tq = [g placeholderWithShape:shp
                                                dataType:MPSDataTypeFloat16
                                                    name:nil];
            MPSGraphTensor *tk = [g placeholderWithShape:shp
                                                dataType:MPSDataTypeFloat16
                                                    name:nil];
            MPSGraphTensor *tv = [g placeholderWithShape:shp
                                                dataType:MPSDataTypeFloat16
                                                    name:nil];
            MPSGraphTensor *tdo = [g placeholderWithShape:shp
                                                 dataType:MPSDataTypeFloat16
                                                     name:nil];
            MPSGraphTensor *qf = [g castTensor:tq toType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *kf = [g castTensor:tk toType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *vf = [g castTensor:tv toType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *dof = [g castTensor:tdo toType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *kt = [g transposeTensor:kf dimension:2 withDimension:3 name:nil];
            MPSGraphTensor *sc = [g
                multiplicationWithPrimaryTensor:[g matrixMultiplicationWithPrimaryTensor:qf
                                                                         secondaryTensor:kt
                                                                                    name:nil]
                                secondaryTensor:[g constantWithScalar:ad.scale
                                                             dataType:MPSDataTypeFloat32]
                                           name:nil];
            // Causal upper-triangular -1e9 mask
            id<MTLBuffer> bmask = mk_shared(dev, (size_t)N * N * 4u);
            float *mp = (float *)bmask.contents;
            for (uint32_t i = 0u; i < N; i++) {
                for (uint32_t j = 0u; j < N; j++) {
                    mp[i * N + j] = (j > i) ? -1e9f : 0.0f;
                }
            }
            MPSGraphTensor *tm = [g placeholderWithShape:@[ @(1), @(1), @(N), @(N) ]
                                                dataType:MPSDataTypeFloat32
                                                    name:nil];
            MPSGraphTensor *p = [g softMaxWithTensor:[g additionWithPrimaryTensor:sc
                                                                  secondaryTensor:tm
                                                                             name:nil]
                                                axis:-1
                                                name:nil];
            MPSGraphTensor *o = [g matrixMultiplicationWithPrimaryTensor:p
                                                         secondaryTensor:vf
                                                                    name:nil];
            MPSGraphTensor *loss = [g
                reductionSumWithTensor:[g multiplicationWithPrimaryTensor:o
                                                          secondaryTensor:dof
                                                                     name:nil]
                                  axes:@[ @(0), @(1), @(2), @(3) ]
                                  name:nil];
            NSDictionary<MPSGraphTensor *, MPSGraphTensor *> *grads =
                [g gradientForPrimaryTensor:loss
                                withTensors:@[ qf, kf, vf ]
                                       name:nil];
            MPSGraphTensor *gq = [g castTensor:grads[qf] toType:MPSDataTypeFloat16 name:nil];
            MPSGraphTensor *gk = [g castTensor:grads[kf] toType:MPSDataTypeFloat16 name:nil];
            MPSGraphTensor *gv = [g castTensor:grads[vf] toType:MPSDataTypeFloat16 name:nil];

            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:q];
            [g encodeToCommandBuffer:mcb
                               feeds:@{
                                   tq : [[MPSGraphTensorData alloc]
                                       initWithMTLBuffer:bq
                                                   shape:shp
                                                dataType:MPSDataTypeFloat16],
                                   tk : [[MPSGraphTensorData alloc]
                                       initWithMTLBuffer:bk
                                                   shape:shp
                                                dataType:MPSDataTypeFloat16],
                                   tv : [[MPSGraphTensorData alloc]
                                       initWithMTLBuffer:bv
                                                   shape:shp
                                                dataType:MPSDataTypeFloat16],
                                   tdo : [[MPSGraphTensorData alloc]
                                       initWithMTLBuffer:bdo
                                                   shape:shp
                                                dataType:MPSDataTypeFloat16],
                                   tm : [[MPSGraphTensorData alloc]
                                       initWithMTLBuffer:bmask
                                                   shape:@[ @(1), @(1), @(N), @(N) ]
                                                dataType:MPSDataTypeFloat32],
                               }
                    targetOperations:nil
                   resultsDictionary:@{
                       gq : [[MPSGraphTensorData alloc]
                           initWithMTLBuffer:mdq
                                       shape:shp
                                    dataType:MPSDataTypeFloat16],
                       gk : [[MPSGraphTensorData alloc]
                           initWithMTLBuffer:mdk
                                       shape:shp
                                    dataType:MPSDataTypeFloat16],
                       gv : [[MPSGraphTensorData alloc]
                           initWithMTLBuffer:mdv
                                       shape:shp
                                    dataType:MPSDataTypeFloat16],
                   }
                 executionDescriptor:nil];
            [mcb commit];
            [mcb waitUntilCompleted];
            double max_d = 0.0;
            for (size_t i = 0u; i < tot; i++) {
                double eq = fabs(load_d(bdq.contents, i, BM_TRAIN_F16) -
                                 load_d(mdq.contents, i, BM_TRAIN_F16));
                double ek = fabs(load_d(bdk.contents, i, BM_TRAIN_F16) -
                                 load_d(mdk.contents, i, BM_TRAIN_F16));
                double ev = fabs(load_d(bdv.contents, i, BM_TRAIN_F16) -
                                 load_d(mdv.contents, i, BM_TRAIN_F16));
                if (eq > max_d) max_d = eq;
                if (ek > max_d) max_d = ek;
                if (ev > max_d) max_d = ev;
            }
            CHECK(max_d < 4e-3, "mpsgraph sdpa autograd parity max_d=%g",
                  max_d);
        }

        bm_gpu_train_free(eng);
    }
}

typedef struct gpu_tsan_arg {
    bm_gpu_train *eng;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    uint64_t seed;
    int fails;
} gpu_tsan_arg;

static void *gpu_tsan_worker(void *varg)
{
    gpu_tsan_arg *a = (gpu_tsan_arg *)varg;
    @autoreleasepool {
        bm_train_rmsnorm_desc rd = {16u, 128u, 1e-5f, BM_TRAIN_F16};
        id<MTLBuffer> bx = mk_shared(a->dev, 16u * 128u * 2u);
        id<MTLBuffer> bw = mk_shared(a->dev, 128u * 2u);
        id<MTLBuffer> bdy = mk_shared(a->dev, 16u * 128u * 2u);
        id<MTLBuffer> bdx = mk_shared(a->dev, 16u * 128u * 2u);
        id<MTLBuffer> bdw = mk_shared(a->dev, 128u * 2u);
        fill_rand(bx.contents, 2048u, BM_TRAIN_F16, a->seed, 1.0);
        fill_rand(bw.contents, 128u, BM_TRAIN_F16, a->seed + 1u, 1.0);
        fill_rand(bdy.contents, 2048u, BM_TRAIN_F16, a->seed + 2u, 1.0);

        bm_train_adamw_desc aw = {512u,  3u,    1e-3f, 0.9f,        0.999f,
                                  1e-8f, 0.01f, 1.0f,  BM_TRAIN_F32};
        id<MTLBuffer> bp = mk_shared(a->dev, 512u * 4u);
        id<MTLBuffer> bg = mk_shared(a->dev, 512u * 4u);
        id<MTLBuffer> bm = mk_shared(a->dev, 512u * 4u);
        id<MTLBuffer> bv = mk_shared(a->dev, 512u * 4u);
        id<MTLBuffer> bno = mk_shared(a->dev, sizeof(bm_train_grad_norm_out));
        fill_rand(bp.contents, 512u, BM_TRAIN_F32, a->seed + 3u, 1.0);
        fill_rand(bg.contents, 512u, BM_TRAIN_F32, a->seed + 4u, 1.0);
        memset(bm.contents, 0, 512u * 4u);
        memset(bv.contents, 0, 512u * 4u);

        for (int it = 0; it < 3; it++) {
            // Blocking call on shared HETERO handle
            if (bm_gpu_train_rmsnorm_bwd(
                    a->eng, &rd, (__bridge void *)bx, (__bridge void *)bw,
                    (__bridge void *)bdy, (__bridge void *)bdx,
                    (__bridge void *)bdw, NULL) != BM_OK) {
                a->fails++;
            }
            if (bm_gpu_train_adamw(a->eng, &aw, (__bridge void *)bp,
                                   (__bridge void *)bg, (__bridge void *)bm,
                                   (__bridge void *)bv, NULL, NULL,
                                   NULL) != BM_OK) {
                a->fails++;
            }
            // Concurrent _encode using per-slot MTLSharedEvent scratch pool!
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            bm_train_grad_gpu_tensor gt = {(__bridge void *)bg, 0u, 512u};
            if (bm_gpu_train_grad_norm_encode(a->eng, (__bridge void *)cb, &gt,
                                              1u, BM_TRAIN_F32, 1.0f, 1e-6f,
                                              (__bridge void *)bno,
                                              0u) != BM_OK) {
                a->fails++;
            }
            if (bm_gpu_train_rmsnorm_bwd_encode(
                    a->eng, (__bridge void *)cb, &rd, (__bridge void *)bx, 0u,
                    (__bridge void *)bw, 0u, (__bridge void *)bdy, 0u,
                    (__bridge void *)bdx, 0u, (__bridge void *)bdw,
                    0u) != BM_OK) {
                a->fails++;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                a->fails++;
            }
        }
    }
    return NULL;
}

static void test_hw_concurrency(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_train *shared_eng = NULL;
    CHECK(bm_gpu_train_create((__bridge void *)dev, (__bridge void *)q,
                              BM_TRAIN_HETERO, &shared_eng, NULL, 0u) == BM_OK,
          "tsan shared create");
    pthread_t th[4];
    gpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].eng = shared_eng;
        args[i].dev = dev;
        args[i].q = q;
        args[i].seed = 15000u + (uint64_t)i * 100u;
        args[i].fails = 0;
        pthread_create(&th[i], NULL, gpu_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "gpu tsan thread %d fails=%d", i,
              args[i].fails);
    }
    bm_gpu_train_free(shared_eng);
}

int main(int argc, char **argv)
{
    int run_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!run_hw) {
        test_cpu_validation();
        test_finite_diff();
        test_cpu_ops_and_traps();
        test_cpu_concurrency();
    } else {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "no Metal device available\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil, "command queue");
            test_hw_xent_and_rmsnorm_and_swiglu(dev, q);
            test_hw_sdpa_bwd(dev, q);
            test_hw_offsets_chaining_and_private(dev, q);
            test_hw_mpsgraph_autograd_parity(dev, q);
            test_hw_concurrency(dev, q);
        }
    }
    if (g_fails != 0) {
        fprintf(stderr, "test_train (%s): %d failure(s)\n",
                run_hw ? "hw" : "cpu", g_fails);
        return 1;
    }
    printf("test_train (%s): PASS\n", run_hw ? "hw" : "cpu");
    return 0;
}
