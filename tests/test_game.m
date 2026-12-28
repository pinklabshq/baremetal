// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/game.h>
#include <baremetal/status.h>

static _Atomic int g_failures = 0;
static _Atomic int g_checks = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        atomic_fetch_add_explicit(&g_checks, 1, memory_order_relaxed);         \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            atomic_fetch_add_explicit(&g_failures, 1, memory_order_relaxed);   \
        }                                                                      \
    } while (0)

static double max_abs_diff(const float *a, const float *b, size_t n)
{
    double mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static uint32_t xorshift32(uint32_t *st)
{
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static float rand_u(uint32_t *st)
{
    return (float)(xorshift32(st) & 0x00FFFFFFu) / (float)0x01000000u;
}

// ---------------------------------------------------------------------------
// Kuhn Poker Exact Extensive-Form Tree Builder (55 nodes, 12 infosets, 24 acts)
// ---------------------------------------------------------------------------
// Cards: 0=J, 1=Q, 2=K. 6 equally likely deals: (0,1),(0,2),(1,0),(1,2),(2,0),(2,1).
// Level 0: node 0 (CHANCE, 6 children)
// Level 1: nodes 1..6 (P1 infosets 0..2 = card J/Q/K; Check=0, Bet=1)
// Level 2: nodes 7..18 (P2: after Check -> infosets 3..5; after Bet -> infosets 6..8)
// Level 3: nodes 19..42 (after Ch-Ch -> 6 terminals; after Ch-Bet -> 6 P1 infosets 9..11;
//                        after Bet-Fold -> 6 terminals; after Bet-Call -> 6 terminals)
// Level 4: nodes 43..54 (after Ch-Bet-Fold -> 6 terminals; after Ch-Bet-Call -> 6 terminals)
typedef struct kuhn_tree {
    uint32_t node_meta[55 * 4];
    uint32_t edge_child[54];
    float edge_prob[54];
    uint32_t level_off[6];
    uint32_t info_meta[12 * 4];
    float payoffs[55];
} kuhn_tree;

static void build_kuhn_poker(kuhn_tree *kt)
{
    memset(kt, 0, sizeof *kt);
    const int deals[6][2] = {{0, 1}, {0, 2}, {1, 0}, {1, 2}, {2, 0}, {2, 1}};
    kt->level_off[0] = 0u;
    kt->level_off[1] = 1u;
    kt->level_off[2] = 7u;
    kt->level_off[3] = 19u;
    kt->level_off[4] = 43u;
    kt->level_off[5] = 55u;

    for (uint32_t I = 0u; I < 12u; I++) {
        uint32_t pl = (I < 3u || I >= 9u) ? 1u : 2u;
        kt->info_meta[I * 4u + 0u] = pl;
        kt->info_meta[I * 4u + 1u] = I * 2u;
        kt->info_meta[I * 4u + 2u] = 2u;
        kt->info_meta[I * 4u + 3u] = 0u;
    }

    uint32_t ec = 0u;
    // Root node 0: CHANCE
    kt->node_meta[0] = BM_GAME_CFR_NODE_CHANCE;
    kt->node_meta[1] = 0u;
    kt->node_meta[2] = ec;
    kt->node_meta[3] = 6u;
    for (uint32_t d = 0u; d < 6u; d++) {
        kt->edge_child[ec] = 1u + d;
        kt->edge_prob[ec] = 1.0f / 6.0f;
        ec++;
    }

    // Level 1: P1 initial decision (nodes 1..6)
    for (uint32_t d = 0u; d < 6u; d++) {
        uint32_t v = 1u + d;
        uint32_t c1 = (uint32_t)deals[d][0];
        kt->node_meta[v * 4u + 0u] = BM_GAME_CFR_NODE_PLAYER1;
        kt->node_meta[v * 4u + 1u] = c1; // infosets 0..2
        kt->node_meta[v * 4u + 2u] = ec;
        kt->node_meta[v * 4u + 3u] = 2u;
        kt->edge_child[ec++] = 7u + 2u * d + 0u; // after Check
        kt->edge_child[ec++] = 7u + 2u * d + 1u; // after Bet
    }

    // Level 2: P2 decision (nodes 7..18)
    for (uint32_t d = 0u; d < 6u; d++) {
        uint32_t c1 = (uint32_t)deals[d][0], c2 = (uint32_t)deals[d][1];
        float show1 = (c1 > c2) ? 1.0f : -1.0f;
        float show2 = (c1 > c2) ? 2.0f : -2.0f;

        // After P1 Check: node 7 + 2*d
        uint32_t vc = 7u + 2u * d;
        kt->node_meta[vc * 4u + 0u] = BM_GAME_CFR_NODE_PLAYER2;
        kt->node_meta[vc * 4u + 1u] = 3u + c2; // infosets 3..5
        kt->node_meta[vc * 4u + 2u] = ec;
        kt->node_meta[vc * 4u + 3u] = 2u;
        uint32_t t_cc = 19u + 4u * d + 0u;
        uint32_t v_cb = 19u + 4u * d + 1u;
        kt->edge_child[ec++] = t_cc;
        kt->edge_child[ec++] = v_cb;
        kt->node_meta[t_cc * 4u + 0u] = BM_GAME_CFR_NODE_TERMINAL;
        kt->payoffs[t_cc] = show1;

        // After P1 Bet: node 7 + 2*d + 1
        uint32_t vb = 7u + 2u * d + 1u;
        kt->node_meta[vb * 4u + 0u] = BM_GAME_CFR_NODE_PLAYER2;
        kt->node_meta[vb * 4u + 1u] = 6u + c2; // infosets 6..8
        kt->node_meta[vb * 4u + 2u] = ec;
        kt->node_meta[vb * 4u + 3u] = 2u;
        uint32_t t_bf = 19u + 4u * d + 2u;
        uint32_t t_bc = 19u + 4u * d + 3u;
        kt->edge_child[ec++] = t_bf;
        kt->edge_child[ec++] = t_bc;
        kt->node_meta[t_bf * 4u + 0u] = BM_GAME_CFR_NODE_TERMINAL;
        kt->payoffs[t_bf] = 1.0f; // P2 folds -> P1 wins ante 1
        kt->node_meta[t_bc * 4u + 0u] = BM_GAME_CFR_NODE_TERMINAL;
        kt->payoffs[t_bc] = show2;
    }

    // Level 3: P1 facing Bet after Check-Bet (nodes 19 + 4*d + 1)
    for (uint32_t d = 0u; d < 6u; d++) {
        uint32_t c1 = (uint32_t)deals[d][0], c2 = (uint32_t)deals[d][1];
        float show2 = (c1 > c2) ? 2.0f : -2.0f;
        uint32_t v_cb = 19u + 4u * d + 1u;
        kt->node_meta[v_cb * 4u + 0u] = BM_GAME_CFR_NODE_PLAYER1;
        kt->node_meta[v_cb * 4u + 1u] = 9u + c1; // infosets 9..11
        kt->node_meta[v_cb * 4u + 2u] = ec;
        kt->node_meta[v_cb * 4u + 3u] = 2u;
        uint32_t t_cbf = 43u + 2u * d + 0u;
        uint32_t t_cbc = 43u + 2u * d + 1u;
        kt->edge_child[ec++] = t_cbf;
        kt->edge_child[ec++] = t_cbc;
        kt->node_meta[t_cbf * 4u + 0u] = BM_GAME_CFR_NODE_TERMINAL;
        kt->payoffs[t_cbf] = -1.0f; // P1 folds -> loses ante 1
        kt->node_meta[t_cbc * 4u + 0u] = BM_GAME_CFR_NODE_TERMINAL;
        kt->payoffs[t_cbc] = show2;
    }
    CHECK(ec == 54u);
}

// General balanced binary tree builder for large node counts (e.g. 255 nodes).
static void build_balanced_tree(uint32_t depth, uint32_t *node_meta,
                                uint32_t *edge_child, float *edge_prob,
                                uint32_t *level_off, uint32_t *info_meta,
                                uint32_t *out_nn, uint32_t *out_ne,
                                uint32_t *out_nl, uint32_t *out_ni,
                                uint32_t *out_ta)
{
    uint32_t nn = (1u << depth) - 1u;
    uint32_t ne = nn - 1u;
    memset(node_meta, 0, nn * 4u * sizeof(uint32_t));
    memset(edge_prob, 0, ne * sizeof(float));
    level_off[0] = 0u;
    for (uint32_t d = 0u; d < depth; d++) {
        level_off[d + 1u] = level_off[d] + (1u << d);
    }
    // Level 0: chance; odd levels: P1; even >0 levels: P2; last level: terminal.
    uint32_t ni = 0u, ta = 0u, ec = 0u;
    for (uint32_t d = 0u; d < depth; d++) {
        uint32_t v0 = level_off[d], v1 = level_off[d + 1u];
        if (d == depth - 1u) {
            for (uint32_t v = v0; v < v1; v++) {
                node_meta[v * 4u + 0u] = BM_GAME_CFR_NODE_TERMINAL;
            }
        } else if (d == 0u) {
            node_meta[0] = BM_GAME_CFR_NODE_CHANCE;
            node_meta[2] = ec;
            node_meta[3] = 2u;
            edge_child[ec] = 1u; edge_prob[ec++] = 0.5f;
            edge_child[ec] = 2u; edge_prob[ec++] = 0.5f;
        } else {
            uint32_t pl = (d & 1u) ? 1u : 2u;
            uint32_t nt = (pl == 1u) ? BM_GAME_CFR_NODE_PLAYER1
                                     : BM_GAME_CFR_NODE_PLAYER2;
            uint32_t cnt = v1 - v0;
            // Pair adjacent nodes into imperfect-information infosets of size 2.
            uint32_t n_is = cnt / 2u;
            if (n_is == 0u) n_is = 1u;
            for (uint32_t k = 0u; k < n_is; k++) {
                info_meta[(ni + k) * 4u + 0u] = pl;
                info_meta[(ni + k) * 4u + 1u] = ta;
                info_meta[(ni + k) * 4u + 2u] = 2u;
                info_meta[(ni + k) * 4u + 3u] = 0u;
                ta += 2u;
            }
            for (uint32_t v = v0; v < v1; v++) {
                uint32_t iid = ni + ((v - v0) % n_is);
                node_meta[v * 4u + 0u] = nt;
                node_meta[v * 4u + 1u] = iid;
                node_meta[v * 4u + 2u] = ec;
                node_meta[v * 4u + 3u] = 2u;
                edge_child[ec++] = 2u * v + 1u;
                edge_child[ec++] = 2u * v + 2u;
            }
            ni += n_is;
        }
    }
    *out_nn = nn; *out_ne = ne; *out_nl = depth; *out_ni = ni; *out_ta = ta;
}

// ---------------------------------------------------------------------------
// Pure-Double References for Cross-Verification
// ---------------------------------------------------------------------------

static void ref_zerosum_omwu_f64(const float *a_f, uint32_t m, uint32_t n,
                                 uint32_t n_iters, float eta_f, double *x_out,
                                 double *y_out)
{
    double amin = INFINITY, amax = -INFINITY;
    for (uint32_t i = 0u; i < m * n; i++) {
        double v = (double)a_f[i];
        if (v < amin) amin = v;
        if (v > amax) amax = v;
    }
    double hs = 0.5 * (amax - amin), mid = 0.5 * (amax + amin);
    if (hs < 1e-37) {
        for (uint32_t i = 0u; i < m; i++) x_out[i] = 1.0 / (double)m;
        for (uint32_t c = 0u; c < n; c++) y_out[c] = 1.0 / (double)n;
        return;
    }
    double an[64 * 64], x[64], y[64], xb[64], yb[64], u[64], w[64], gxp[64], gyp[64];
    for (uint32_t i = 0u; i < m * n; i++) an[i] = ((double)a_f[i] - mid) / hs;
    for (uint32_t i = 0u; i < m; i++) {
        x[i] = 1.0 / m; xb[i] = 0.0; u[i] = 0.0; gxp[i] = 0.0;
    }
    for (uint32_t c = 0u; c < n; c++) {
        y[c] = 1.0 / n; yb[c] = 0.0; w[c] = 0.0; gyp[c] = 0.0;
    }
    double eta = eta_f == 0.0f ? 0.5 : (double)eta_f;
    for (uint32_t it = 0u; it < n_iters; it++) {
        double gx[64], gy[64];
        for (uint32_t i = 0u; i < m; i++) {
            double s = 0.0;
            for (uint32_t c = 0u; c < n; c++) s += an[i * n + c] * y[c];
            gx[i] = s;
        }
        for (uint32_t c = 0u; c < n; c++) {
            double s = 0.0;
            for (uint32_t i = 0u; i < m; i++) s += an[i * n + c] * x[i];
            gy[c] = s;
        }
        for (uint32_t i = 0u; i < m; i++) {
            u[i] -= eta * (it == 0u ? gx[i] : (2.0 * gx[i] - gxp[i]));
            gxp[i] = gx[i];
        }
        for (uint32_t c = 0u; c < n; c++) {
            w[c] += eta * (it == 0u ? gy[c] : (2.0 * gy[c] - gyp[c]));
            gyp[c] = gy[c];
        }
        double umx = u[0], wmx = w[0];
        for (uint32_t i = 1u; i < m; i++) if (u[i] > umx) umx = u[i];
        for (uint32_t c = 1u; c < n; c++) if (w[c] > wmx) wmx = w[c];
        double sx = 0.0, sy = 0.0;
        for (uint32_t i = 0u; i < m; i++) {
            double d = u[i] - umx; u[i] = d < -60.0 ? -60.0 : d;
            x[i] = exp(u[i]); sx += x[i];
        }
        for (uint32_t c = 0u; c < n; c++) {
            double d = w[c] - wmx; w[c] = d < -60.0 ? -60.0 : d;
            y[c] = exp(w[c]); sy += y[c];
        }
        double wt = (double)(it + 1u);
        for (uint32_t i = 0u; i < m; i++) { x[i] /= sx; xb[i] += wt * x[i]; }
        for (uint32_t c = 0u; c < n; c++) { y[c] /= sy; yb[c] += wt * y[c]; }
    }
    double sx = 0.0, sy = 0.0;
    for (uint32_t i = 0u; i < m; i++) sx += xb[i];
    for (uint32_t c = 0u; c < n; c++) sy += yb[c];
    for (uint32_t i = 0u; i < m; i++) x_out[i] = xb[i] / sx;
    for (uint32_t c = 0u; c < n; c++) y_out[c] = yb[c] / sy;
}

static void ref_replicator_sym_f64(const float *a_f, const float *x0_f,
                                   uint32_t m, uint32_t n_steps, double dt,
                                   double *x_out)
{
    double x[64], z[64], xt[64], k1[64], k2[64], k3[64], k4[64];
    int alive[64];
    double s0 = 0.0;
    for (uint32_t i = 0u; i < m; i++) s0 += (double)x0_f[i];
    double zmx = -INFINITY;
    for (uint32_t i = 0u; i < m; i++) {
        x[i] = (double)x0_f[i] / s0;
        alive[i] = x[i] > 0.0;
        z[i] = alive[i] ? log(x[i]) : -INFINITY;
        if (alive[i] && z[i] > zmx) zmx = z[i];
    }
    for (uint32_t i = 0u; i < m; i++) if (alive[i]) z[i] -= zmx;

    for (uint32_t st = 0u; st < n_steps; st++) {
        for (uint32_t i = 0u; i < m; i++) {
            double s = 0.0;
            for (uint32_t c = 0u; c < m; c++) s += (double)a_f[i * m + c] * x[c];
            k1[i] = s;
        }
        double mx = -INFINITY, sm = 0.0;
        for (uint32_t i = 0u; i < m; i++) if (alive[i] && z[i] + 0.5 * dt * k1[i] > mx) mx = z[i] + 0.5 * dt * k1[i];
        for (uint32_t i = 0u; i < m; i++) { xt[i] = alive[i] ? exp(z[i] + 0.5 * dt * k1[i] - mx) : 0.0; sm += xt[i]; }
        for (uint32_t i = 0u; i < m; i++) xt[i] /= sm;

        for (uint32_t i = 0u; i < m; i++) {
            double s = 0.0;
            for (uint32_t c = 0u; c < m; c++) s += (double)a_f[i * m + c] * xt[c];
            k2[i] = s;
        }
        mx = -INFINITY; sm = 0.0;
        for (uint32_t i = 0u; i < m; i++) if (alive[i] && z[i] + 0.5 * dt * k2[i] > mx) mx = z[i] + 0.5 * dt * k2[i];
        for (uint32_t i = 0u; i < m; i++) { xt[i] = alive[i] ? exp(z[i] + 0.5 * dt * k2[i] - mx) : 0.0; sm += xt[i]; }
        for (uint32_t i = 0u; i < m; i++) xt[i] /= sm;

        for (uint32_t i = 0u; i < m; i++) {
            double s = 0.0;
            for (uint32_t c = 0u; c < m; c++) s += (double)a_f[i * m + c] * xt[c];
            k3[i] = s;
        }
        mx = -INFINITY; sm = 0.0;
        for (uint32_t i = 0u; i < m; i++) if (alive[i] && z[i] + dt * k3[i] > mx) mx = z[i] + dt * k3[i];
        for (uint32_t i = 0u; i < m; i++) { xt[i] = alive[i] ? exp(z[i] + dt * k3[i] - mx) : 0.0; sm += xt[i]; }
        for (uint32_t i = 0u; i < m; i++) xt[i] /= sm;

        mx = -INFINITY; sm = 0.0;
        for (uint32_t i = 0u; i < m; i++) {
            double s = 0.0;
            for (uint32_t c = 0u; c < m; c++) s += (double)a_f[i * m + c] * xt[c];
            k4[i] = s;
            if (alive[i]) {
                z[i] += (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
                if (z[i] > mx) mx = z[i];
            }
        }
        for (uint32_t i = 0u; i < m; i++) {
            if (alive[i]) { z[i] -= mx; x[i] = exp(z[i]); sm += x[i]; }
            else x[i] = 0.0;
        }
        for (uint32_t i = 0u; i < m; i++) x[i] /= sm;
    }
    for (uint32_t i = 0u; i < m; i++) x_out[i] = x[i];
}

// ---------------------------------------------------------------------------
// CPU Test 1: Strict ARG -> NONFINITE -> RANGE, FLT_MIN & Overlap Validation
// ---------------------------------------------------------------------------

static void test_cpu_validation(void)
{
    printf("  [cpu] strict ARG -> NONFINITE -> RANGE, FLT_MIN & overlap checks...\n");
    // 1. Zero-Sum
    {
        bm_game_zerosum_params pm = bm_game_zerosum_params_default(4u, 4u, 4u, 16u);
        CHECK(bm_game_zerosum_params_check(&pm) == BM_OK);
        CHECK(bm_game_zerosum_params_check(NULL) == BM_ERR_ARG);
        bm_game_zerosum_params bad = pm;
        bad.m = 1u; CHECK(bm_game_zerosum_params_check(&bad) == BM_ERR_ARG);
        bad = pm; bad.algo = 9u; CHECK(bm_game_zerosum_params_check(&bad) == BM_ERR_ARG);
        bad = pm; bad.flags = 128u; CHECK(bm_game_zerosum_params_check(&bad) == BM_ERR_ARG);
        bad = pm; bad.step_size = NAN; CHECK(bm_game_zerosum_params_check(&bad) == BM_ERR_NONFINITE);
        bad = pm; bad.step_size = -0.1f; CHECK(bm_game_zerosum_params_check(&bad) == BM_ERR_RANGE);
        bad = pm; bad.step_size = 4.0e-39f; CHECK(bm_game_zerosum_params_check(&bad) == BM_ERR_RANGE);
        bad = pm; bad.tol = NAN; bad.step_size = -1.0f;
        CHECK(bm_game_zerosum_params_check(&bad) == BM_ERR_NONFINITE);

        float a_buf[64], x_buf[16], y_buf[16];
        for (int i = 0; i < 64; i++) a_buf[i] = (float)(i % 5) - 2.0f;
        CHECK(bm_cpu_game_zerosum_f32(NULL, x_buf, y_buf, NULL, &pm, NULL) == BM_ERR_ARG);
        CHECK(bm_cpu_game_zerosum_f32(a_buf, a_buf, y_buf, NULL, &pm, NULL) == BM_ERR_ARG);
        a_buf[33] = NAN;
        CHECK(bm_cpu_game_zerosum_f32(a_buf, x_buf, y_buf, NULL, &pm, NULL) == BM_ERR_NONFINITE);
    }
    // 2. CFR
    {
        kuhn_tree kt;
        build_kuhn_poker(&kt);
        bm_game_cfr_params pm = bm_game_cfr_params_default(2u, 55u, 54u, 5u, 12u, 24u, 16u);
        CHECK(bm_game_cfr_params_check(&pm) == BM_OK);
        bm_game_cfr_params bad = pm;
        bad.n_edges = 50u; CHECK(bm_game_cfr_params_check(&bad) == BM_ERR_ARG);
        bad = pm; bad.dcfr_alpha = NAN; bad.dcfr_gamma = -1.0f;
        CHECK(bm_game_cfr_params_check(&bad) == BM_ERR_NONFINITE);
        bad = pm; bad.dcfr_alpha = 4.0e-39f;
        CHECK(bm_game_cfr_params_check(&bad) == BM_ERR_RANGE);

        float pay[2 * 55], strat[2 * 24];
        memcpy(pay, kt.payoffs, 55u * sizeof(float));
        memcpy(pay + 55u, kt.payoffs, 55u * sizeof(float));
        CHECK(bm_cpu_game_cfr_f32(kt.node_meta, kt.edge_child, kt.edge_prob,
                                  kt.level_off, kt.info_meta, pay, strat, NULL,
                                  &pm, NULL) == BM_OK);
        // NONFINITE > RANGE: chance prob out of range AND payoff NaN -> NONFINITE!
        kt.edge_prob[0] = -0.5f;
        CHECK(bm_cpu_game_cfr_f32(kt.node_meta, kt.edge_child, kt.edge_prob,
                                  kt.level_off, kt.info_meta, pay, strat, NULL,
                                  &pm, NULL) == BM_ERR_RANGE);
        pay[70] = NAN;
        CHECK(bm_cpu_game_cfr_f32(kt.node_meta, kt.edge_child, kt.edge_prob,
                                  kt.level_off, kt.info_meta, pay, strat, NULL,
                                  &pm, NULL) == BM_ERR_NONFINITE);
    }
    // 3. QRE
    {
        bm_game_qre_params pm = bm_game_qre_params_default(2u, 4u, 4u, 8u, 5.0f);
        CHECK(bm_game_qre_params_check(&pm) == BM_OK);
        bm_game_qre_params bad = pm;
        bad.lambda_max = NAN; bad.damping = -1.0f;
        CHECK(bm_game_qre_params_check(&bad) == BM_ERR_NONFINITE);
        bad = pm; bad.lambda_max = 4.0e-39f;
        CHECK(bm_game_qre_params_check(&bad) == BM_ERR_RANGE);
    }
    // 4. CE
    {
        bm_game_ce_params pm = bm_game_ce_params_default(2u, 4u, 4u, 16u);
        CHECK(bm_game_ce_params_check(&pm) == BM_OK);
        bm_game_ce_params bad = pm;
        bad.welfare_weight = NAN; bad.tol = -1.0f;
        CHECK(bm_game_ce_params_check(&bad) == BM_ERR_NONFINITE);
        bad = pm; bad.step_scale = 4.0e-39f;
        CHECK(bm_game_ce_params_check(&bad) == BM_ERR_RANGE);
    }
    // 5. Replicator (NONFINITE > RANGE across games)
    {
        bm_game_replicator_params pm = bm_game_replicator_params_default(2u, 3u, 10u, 0.05f);
        CHECK(bm_game_replicator_params_check(&pm) == BM_OK);
        bm_game_replicator_params bad = pm;
        bad.dt = 4.0e-39f; CHECK(bm_game_replicator_params_check(&bad) == BM_ERR_RANGE);
        bad = pm; bad.mut_rate = NAN; bad.dt = -1.0f;
        CHECK(bm_game_replicator_params_check(&bad) == BM_ERR_NONFINITE);

        float a_buf[18] = {0}, x0_buf[6] = {-0.1f, 0.5f, 0.6f, 0.3f, 0.3f, 0.4f};
        float xo_buf[6];
        CHECK(bm_cpu_game_replicator_f32(a_buf, x0_buf, NULL, NULL, NULL, NULL,
                                         xo_buf, NULL, NULL, &pm, NULL) == BM_ERR_RANGE);
        // Game 0 has RANGE, game 1 has NONFINITE -> must return NONFINITE!
        x0_buf[5] = NAN;
        CHECK(bm_cpu_game_replicator_f32(a_buf, x0_buf, NULL, NULL, NULL, NULL,
                                         xo_buf, NULL, NULL, &pm, NULL) == BM_ERR_NONFINITE);
    }
    // 6. Shapley (NONFINITE > RANGE in MC voting)
    {
        bm_game_shapley_params pm = bm_game_shapley_params_default(2u, 4u);
        pm.coop_mode = BM_GAME_SHAPLEY_MC_VOTING;
        pm.n_samples = 16u;
        pm.quota = 2.0f;
        CHECK(bm_game_shapley_params_check(&pm) == BM_OK);
        bm_game_shapley_params bad = pm;
        bad.quota = 4.0e-39f; CHECK(bm_game_shapley_params_check(&bad) == BM_ERR_RANGE);
        float w_buf[8] = {-1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        float phi_buf[8];
        CHECK(bm_cpu_game_shapley_f32(w_buf, NULL, phi_buf, NULL, NULL, &pm, NULL) == BM_ERR_RANGE);
        w_buf[7] = INFINITY;
        CHECK(bm_cpu_game_shapley_f32(w_buf, NULL, phi_buf, NULL, NULL, &pm, NULL) == BM_ERR_NONFINITE);
    }
}

// ---------------------------------------------------------------------------
// CPU Test 2: Analytical Mathematical Proofs across All 6 Pillars
// ---------------------------------------------------------------------------

static void test_cpu_analytical_proofs(void)
{
    printf("  [cpu] exact analytical proofs across all 6 pillars...\n");

    // --- PILLAR 1: Zero-Sum Minimax, Matching Pennies, RPS, Asymmetric 2x2,
    //               Dominated Elimination, Affine Equivariance, Pure-Double Parity ---
    {
        // Matching Pennies: A = [1, -1; -1, 1] -> v = 0, x = y = (0.5, 0.5)
        float mp[4] = {1.0f, -1.0f, -1.0f, 1.0f};
        float x_out[4], y_out[4], dg[4];
        bm_game_zerosum_params pm = bm_game_zerosum_params_default(1u, 2u, 2u, 200u);
        CHECK(bm_cpu_game_zerosum_f32(mp, x_out, y_out, dg, &pm, NULL) == BM_OK);
        CHECK(fabsf(dg[0]) < 1.0e-5f && dg[3] < 1.0e-5f);
        CHECK(fabsf(x_out[0] - 0.5f) < 1.0e-5f && fabsf(y_out[0] - 0.5f) < 1.0e-5f);

        // Rock-Paper-Scissors: A = [0, -1, 1; 1, 0, -1; -1, 1, 0] -> p = (1/3,1/3,1/3)
        float rps[9] = {0.0f, -1.0f, 1.0f, 1.0f, 0.0f, -1.0f, -1.0f, 1.0f, 0.0f};
        pm = bm_game_zerosum_params_default(1u, 3u, 3u, 300u);
        CHECK(bm_cpu_game_zerosum_f32(rps, x_out, y_out, dg, &pm, NULL) == BM_OK);
        CHECK(fabsf(dg[0]) < 1.0e-5f && dg[3] < 1.0e-5f);
        for (int i = 0; i < 3; i++) {
            CHECK(fabsf(x_out[i] - 1.0f / 3.0f) < 1.0e-5f);
            CHECK(fabsf(y_out[i] - 1.0f / 3.0f) < 1.0e-5f);
        }

        // Asymmetric 2x2: A = [3, -1; -2, 4] -> v = (12 - 2)/(3 + 1 + 2 + 4) = 1.0
        // Exact saddle: x = (0.6, 0.4), y = (0.5, 0.5), v = 1.0.
        float asym_a[4] = {3.0f, -1.0f, -2.0f, 4.0f};
        float v_exact = (3.0f * 4.0f - (-1.0f) * (-2.0f)) / (3.0f - (-1.0f) - (-2.0f) + 4.0f);
        pm = bm_game_zerosum_params_default(1u, 2u, 2u, 1500u);
        pm.algo = BM_GAME_ZEROSUM_RM_PLUS;
        CHECK(bm_cpu_game_zerosum_f32(asym_a, x_out, y_out, dg, &pm, NULL) == BM_OK);
        CHECK(fabsf(dg[0] - v_exact) < 1.0e-4f);
        CHECK(dg[3] < 1.0e-4f);
        pm.algo = BM_GAME_ZEROSUM_OMWU;
        CHECK(bm_cpu_game_zerosum_f32(asym_a, x_out, y_out, dg, &pm, NULL) == BM_OK);
        CHECK(fabsf(dg[0] - v_exact) < 1.0e-4f);
        CHECK(dg[3] < 1.0e-4f);

        // Affine Payoff Equivariance: v(alpha*A + beta) = alpha*v(A) + beta
        float alpha_sc = 3.75f, beta_sh = -12.5f;
        float asym_aff[4], x_aff[2], y_aff[2], dg_aff[4];
        for (int i = 0; i < 4; i++) asym_aff[i] = alpha_sc * asym_a[i] + beta_sh;
        CHECK(bm_cpu_game_zerosum_f32(asym_aff, x_aff, y_aff, dg_aff, &pm, NULL) == BM_OK);
        CHECK(fabsf(dg_aff[0] - (alpha_sc * dg[0] + beta_sh)) < 1.0e-4f);
        CHECK(max_abs_diff(x_out, x_aff, 2u) < 1.0e-5);
        CHECK(max_abs_diff(y_out, y_aff, 2u) < 1.0e-5);

        // Strictly-Dominated Strategy Elimination (Row minimizes: row 2 strictly > row 0,1)
        float dom_a[9] = {
            1.0f, -1.0f, -5.0f,
            -1.0f, 1.0f, -4.0f,
            5.0f, 6.0f, 7.0f
        };
        // Row 2 is strictly dominated (much higher loss); Col 2 is strictly dominated (much lower payoff).
        pm = bm_game_zerosum_params_default(1u, 3u, 3u, 1000u);
        pm.algo = BM_GAME_ZEROSUM_RM_PLUS;
        CHECK(bm_cpu_game_zerosum_f32(dom_a, x_out, y_out, dg, &pm, NULL) == BM_OK);
        CHECK(x_out[2] < 1.0e-3f && y_out[2] < 1.0e-3f && dg[3] < 1.0e-3f);

        // Pure-double parity on random 8x8 OMWU
        uint32_t rng = 0x12345678u;
        float mat8[64], x8[8], y8[8];
        for (int i = 0; i < 64; i++) mat8[i] = 2.0f * rand_u(&rng) - 1.0f;
        pm = bm_game_zerosum_params_default(1u, 8u, 8u, 128u);
        pm.algo = BM_GAME_ZEROSUM_OMWU;
        CHECK(bm_cpu_game_zerosum_f32(mat8, x8, y8, dg, &pm, NULL) == BM_OK);
        double xr8[8], yr8[8];
        ref_zerosum_omwu_f64(mat8, 8u, 8u, 128u, 0.0f, xr8, yr8);
        double mx_d = 0.0;
        for (int i = 0; i < 8; i++) {
            mx_d = fmax(mx_d, fabs((double)x8[i] - xr8[i]));
            mx_d = fmax(mx_d, fabs((double)y8[i] - yr8[i]));
        }
        CHECK(mx_d < 1.0e-5);
    }

    // --- PILLAR 2: Kuhn Poker Exact Nash Value (-1/18), Exploitability, Simplex ---
    {
        kuhn_tree kt;
        build_kuhn_poker(&kt);
        float strat_cfr[24], dg_cfr[4];
        bm_game_cfr_params pm = bm_game_cfr_params_default(1u, 55u, 54u, 5u, 12u, 24u, 1000u);
        pm.algo = BM_GAME_CFR_PLUS;
        CHECK(bm_cpu_game_cfr_f32(kt.node_meta, kt.edge_child, kt.edge_prob,
                                  kt.level_off, kt.info_meta, kt.payoffs,
                                  strat_cfr, dg_cfr, &pm, NULL) == BM_OK);
        double kuhn_exact = -1.0 / 18.0;
        CHECK(fabs((double)dg_cfr[0] - kuhn_exact) < 1.0e-4);
        CHECK(dg_cfr[3] < 1.0e-3f);
        // Check simplex normalization for all 12 infosets
        for (uint32_t I = 0u; I < 12u; I++) {
            float s = strat_cfr[I * 2u] + strat_cfr[I * 2u + 1u];
            CHECK(fabsf(s - 1.0f) < 1.0e-6f);
            CHECK(strat_cfr[I * 2u] >= 0.0f && strat_cfr[I * 2u + 1u] >= 0.0f);
        }
        // DCFR also converges to -1/18 with low exploitability
        pm.algo = BM_GAME_CFR_DCFR;
        CHECK(bm_cpu_game_cfr_f32(kt.node_meta, kt.edge_child, kt.edge_prob,
                                  kt.level_off, kt.info_meta, kt.payoffs,
                                  strat_cfr, dg_cfr, &pm, NULL) == BM_OK);
        CHECK(fabs((double)dg_cfr[0] - kuhn_exact) < 1.0e-3);
        CHECK(dg_cfr[3] < 1.0e-3f);
    }

    // --- PILLAR 3: Logit QRE Prisoner's Dilemma, Battle of Sexes, Stag Hunt,
    //               Shift Invariance & Fixed-Point Residual ---
    {
        // Prisoner's Dilemma: A = [3, 0; 5, 1], B = [3, 5; 0, 1]
        float pd_a[4] = {3.0f, 0.0f, 5.0f, 1.0f};
        float pd_b[4] = {3.0f, 5.0f, 0.0f, 1.0f};
        float sx[2], sy[2], dg[4];
        bm_game_qre_params pm = bm_game_qre_params_default(1u, 2u, 2u, 32u, 20.0f);
        CHECK(bm_cpu_game_qre_f32(pd_a, pd_b, sx, sy, dg, &pm, NULL) == BM_OK);
        CHECK(dg[0] < 1.0e-5f); // exact logit fixed-point residual
        CHECK(dg[1] < 1.0e-5f); // exact Nash exploitability
        CHECK(sx[1] > 0.99999f && sy[1] > 0.99999f); // unique Defect equilibrium

        // Battle of the Sexes: A = [3, 0; 0, 2], B = [2, 0; 0, 3]
        float bos_a[4] = {3.0f, 0.0f, 0.0f, 2.0f};
        float bos_b[4] = {2.0f, 0.0f, 0.0f, 3.0f};
        pm = bm_game_qre_params_default(1u, 2u, 2u, 32u, 4.0f);
        CHECK(bm_cpu_game_qre_f32(bos_a, bos_b, sx, sy, dg, &pm, NULL) == BM_OK);
        CHECK(dg[0] < 1.0e-5f);
        // Constant-shift invariance (+500 to A, -300 to B)
        float bos_as[4], bos_bs[4], sxs[2], sys[2], dgs[4];
        for (int i = 0; i < 4; i++) {
            bos_as[i] = bos_a[i] + 500.0f;
            bos_bs[i] = bos_b[i] - 300.0f;
        }
        CHECK(bm_cpu_game_qre_f32(bos_as, bos_bs, sxs, sys, dgs, &pm, NULL) == BM_OK);
        CHECK(max_abs_diff(sx, sxs, 2u) < 1.0e-5);
        CHECK(max_abs_diff(sy, sys, 2u) < 1.0e-5);

        // Stag Hunt: A = [4, 0; 3, 2], B = [4, 3; 0, 2] -> QRE residual < 1e-5
        float sh_a[4] = {4.0f, 0.0f, 3.0f, 2.0f};
        float sh_b[4] = {4.0f, 3.0f, 0.0f, 2.0f};
        pm = bm_game_qre_params_default(1u, 2u, 2u, 32u, 5.0f);
        CHECK(bm_cpu_game_qre_f32(sh_a, sh_b, sx, sy, dg, &pm, NULL) == BM_OK);
        CHECK(dg[0] < 1.0e-5f);
    }

    // --- PILLAR 4: Chicken Optimal Utilitarian CE, Simplex, Nash Embedding,
    //               Zero-Sum CE-Minimax Identity ---
    {
        // Aumann Chicken: A = [0, 5; 1, 4], B = [0, 1; 5, 4]
        // Exact optimal utilitarian CE = (0, 1/3; 1/3, 1/3), welfare = 20/3 = 6.6667!
        float ch_a[4] = {0.0f, 5.0f, 1.0f, 4.0f};
        float ch_b[4] = {0.0f, 1.0f, 5.0f, 4.0f};
        float mu[4], dg[4];
        bm_game_ce_params pm = bm_game_ce_params_default(1u, 2u, 2u, 1024u);
        pm.welfare_weight = 1.0f;
        pm.flags = BM_GAME_CE_FLAG_FIXED_ITERS;
        CHECK(bm_cpu_game_ce_f32(ch_a, ch_b, mu, dg, &pm, NULL) == BM_OK);
        CHECK(dg[0] < 1.0e-4f); // zero swap-regret violation
        CHECK(fabsf(mu[0] + mu[1] + mu[2] + mu[3] - 1.0f) < 1.0e-6f);
        CHECK(mu[0] < 1.0e-3f);
        CHECK(fabsf(mu[1] - 1.0f / 3.0f) < 2.0e-3f);
        CHECK(fabsf(mu[2] - 1.0f / 3.0f) < 2.0e-3f);
        CHECK(fabsf(mu[3] - 1.0f / 3.0f) < 2.0e-3f);
        CHECK(dg[3] > 6.65f); // strictly dominates every NE (max NE welfare = 6.0)!

        // Zero-Sum CE-Minimax Value Identity: B = -A -> E[A] == v*!
        float zs_a[4] = {3.0f, -1.0f, -2.0f, 4.0f};
        float zs_b[4] = {-3.0f, 1.0f, 2.0f, -4.0f};
        pm = bm_game_ce_params_default(1u, 2u, 2u, 1024u);
        pm.welfare_weight = 0.0f;
        CHECK(bm_cpu_game_ce_f32(zs_a, zs_b, mu, dg, &pm, NULL) == BM_OK);
        CHECK(dg[0] < 1.0e-4f);
        CHECK(fabsf(dg[1] - 1.0f) < 1.0e-3f); // exact minimax value v* = 1.0!

        // Exact Nash-Product Embedding check: mu = x * y^T has 0 swap regret
        float mp_a[4] = {1.0f, -1.0f, -1.0f, 1.0f};
        float mp_b[4] = {-1.0f, 1.0f, 1.0f, -1.0f};
        pm.algo = BM_GAME_CE_SWAP_RM;
        CHECK(bm_cpu_game_ce_f32(mp_a, mp_b, mu, dg, &pm, NULL) == BM_OK);
        CHECK(dg[0] < 1.0e-4f);

        // CCE PDHG on Chicken
        pm.algo = BM_GAME_CE_CCE_PDHG;
        pm.welfare_weight = 1.0f;
        CHECK(bm_cpu_game_ce_f32(ch_a, ch_b, mu, dg, &pm, NULL) == BM_OK);
        CHECK(dg[0] < 1.0e-4f && dg[3] > 6.65f);
    }

    // --- PILLAR 5: RPS Hamiltonian Constant of Motion, Hawk-Dove ESS,
    //               Boundary Invariance, Simplex & Pure-Double Parity ---
    {
        // Rock-Paper-Scissors: H(x) = x1*x2*x3 = const over T = 10.0 (200 steps, dt=0.05)
        float rps[9] = {0.0f, -1.0f, 1.0f, 1.0f, 0.0f, -1.0f, -1.0f, 1.0f, 0.0f};
        float x0[3] = {0.5f, 0.3f, 0.2f}, xo[3], dg[4];
        float h0 = x0[0] * x0[1] * x0[2];
        bm_game_replicator_params pm = bm_game_replicator_params_default(1u, 3u, 200u, 0.05f);
        CHECK(bm_cpu_game_replicator_f32(rps, x0, NULL, NULL, NULL, NULL, xo, NULL, dg, &pm, NULL) == BM_OK);
        float h1 = xo[0] * xo[1] * xo[2];
        CHECK(fabsf(h1 - h0) < 1.0e-5f);
        CHECK(fabsf(xo[0] + xo[1] + xo[2] - 1.0f) < 1.0e-6f);
        CHECK(xo[0] > 0.0f && xo[1] > 0.0f && xo[2] > 0.0f);

        // Pure-double parity
        double xr[3];
        ref_replicator_sym_f64(rps, x0, 3u, 200u, 0.05, xr);
        for (int i = 0; i < 3; i++) CHECK(fabs((double)xo[i] - xr[i]) < 1.0e-5);

        // Hawk-Dove Analytical Interior ESS: V = 2, C = 5 -> x* = V/C = 0.4
        // A = [(V-C)/2, V; 0, V/2] = [-1.5, 2.0; 0.0, 1.0]
        float hd[4] = {-1.5f, 2.0f, 0.0f, 1.0f};
        float x0_hd[2] = {0.8f, 0.2f}, xo_hd[2];
        pm = bm_game_replicator_params_default(1u, 2u, 400u, 0.05f);
        CHECK(bm_cpu_game_replicator_f32(hd, x0_hd, NULL, NULL, NULL, NULL, xo_hd, NULL, dg, &pm, NULL) == BM_OK);
        CHECK(fabsf(xo_hd[0] - 0.4f) < 1.0e-5f);
        CHECK(fabsf(xo_hd[1] - 0.6f) < 1.0e-5f);
        CHECK(dg[3] < 1.0e-5f); // rest point speed_l1 -> 0

        // Mutation-Free Boundary Face Invariance: x0[2] == 0 -> xo[2] == 0 identically!
        float x0_bd[3] = {0.6f, 0.4f, 0.0f};
        pm = bm_game_replicator_params_default(1u, 3u, 100u, 0.05f);
        CHECK(bm_cpu_game_replicator_f32(rps, x0_bd, NULL, NULL, NULL, NULL, xo, NULL, dg, &pm, NULL) == BM_OK);
        CHECK(xo[2] == 0.0f);
        CHECK(fabsf(xo[0] + xo[1] - 1.0f) < 1.0e-6f);
    }

    // --- PILLAR 6: Exact Shapley Efficiency, Symmetry, Null-Player, Additivity,
    //               Airport Closed Form & Weighted-Voting Banzhaf Closed Form ---
    {
        // 6-player Airport game: costs c = [1, 3, 3, 7, 10, 0] (player 5 is dummy, 1 & 2 symmetric!)
        const uint32_t np = 6u, nc = 1u << np;
        float costs[6] = {1.0f, 3.0f, 3.0f, 7.0f, 10.0f, 0.0f};
        float v_air[64], v_lin[64], v_sum[64];
        for (uint32_t s = 0u; s < nc; s++) {
            float mx = 0.0f, sl = 0.0f;
            for (uint32_t i = 0u; i < np; i++) {
                if ((s >> i) & 1u) {
                    if (costs[i] > mx) mx = costs[i];
                    sl += (float)(i + 1u) * 0.5f;
                }
            }
            v_air[s] = mx;
            v_lin[s] = sl;
            v_sum[s] = mx + sl;
        }
        float phi_a[6], bz_a[6], dg_a[4], phi_l[6], phi_s[6];
        bm_game_shapley_params pm = bm_game_shapley_params_default(1u, np);
        CHECK(bm_cpu_game_shapley_f32(v_air, NULL, phi_a, bz_a, dg_a, &pm, NULL) == BM_OK);
        CHECK(bm_cpu_game_shapley_f32(v_lin, NULL, phi_l, NULL, NULL, &pm, NULL) == BM_OK);
        CHECK(bm_cpu_game_shapley_f32(v_sum, NULL, phi_s, NULL, NULL, &pm, NULL) == BM_OK);

        // Efficiency: sum(phi) == v(N) - v(empty) = 10.0
        CHECK(dg_a[2] < 1.0e-6f);
        // Null-player axiom: player 5 (cost 0) has phi == 0
        CHECK(fabsf(phi_a[5]) < 1.0e-6f);
        // Symmetry axiom: players 1 & 2 (cost 3) have identical phi
        CHECK(fabsf(phi_a[1] - phi_a[2]) < 1.0e-6f);
        // Analytical Airport closed form (sorted nonzero: 0, 1, 3, 3, 7, 10):
        // c=(0,1,3,3,7,10): phi(0)=0, phi(1)=1/5, phi(3)=1/5 + 2/4 = 0.7,
        //                   phi(7)=0.7 + 4/2 = 2.7, phi(10)=2.7 + 3/1 = 5.7
        CHECK(fabsf(phi_a[0] - 0.2f) < 1.0e-6f);
        CHECK(fabsf(phi_a[1] - 0.7f) < 1.0e-6f);
        CHECK(fabsf(phi_a[2] - 0.7f) < 1.0e-6f);
        CHECK(fabsf(phi_a[3] - 2.7f) < 1.0e-6f);
        CHECK(fabsf(phi_a[4] - 5.7f) < 1.0e-6f);
        // Additivity axiom: phi(v_air + v_lin) == phi(v_air) + phi(v_lin)
        for (uint32_t i = 0u; i < np; i++) {
            CHECK(fabsf(phi_s[i] - (phi_a[i] + phi_l[i])) < 1.0e-6f);
        }

        // Exact Weighted-Voting Banzhaf closed form: [6; 4, 3, 2, 1] (n=4)
        // Winning coalitions (sum >= 6): {0,1}(7), {0,2}(6), {0,1,2}(9), {0,1,3}(8),
        //   {0,2,3}(7), {1,2,3}(6), {0,1,2,3}(10) -> 7 winning coalitions.
        // Swings (out of 2^3 = 8):
        //   P0(4): {1},{2},{1,3},{2,3} -> 4 swings -> bz=0.5 (wait: {1,2} sums 5 -> {0,1,2} wins -> +1 = 5 swings! bz=5/8=0.625)
        //   P1(3): {0},{0,3},{2,3} -> 3 swings -> bz=3/8=0.375
        //   P2(2): {0},{0,3},{1,3} -> 3 swings -> bz=3/8=0.375
        //   P3(1): {1,2} -> 1 swing -> bz=1/8=0.125
        float wv_w[4] = {4.0f, 3.0f, 2.0f, 1.0f};
        float v_wv[16];
        for (uint32_t s = 0u; s < 16u; s++) {
            float ws = 0.0f;
            for (uint32_t i = 0u; i < 4u; i++) if ((s >> i) & 1u) ws += wv_w[i];
            v_wv[s] = ws >= 6.0f ? 1.0f : 0.0f;
        }
        float phi_wv[4], bz_wv[4], dg_wv[4];
        pm = bm_game_shapley_params_default(1u, 4u);
        CHECK(bm_cpu_game_shapley_f32(v_wv, NULL, phi_wv, bz_wv, dg_wv, &pm, NULL) == BM_OK);
        CHECK(fabsf(bz_wv[0] - 0.625f) < 1.0e-6f);
        CHECK(fabsf(bz_wv[1] - 0.375f) < 1.0e-6f);
        CHECK(fabsf(bz_wv[2] - 0.375f) < 1.0e-6f);
        CHECK(fabsf(bz_wv[3] - 0.125f) < 1.0e-6f);
        CHECK(dg_wv[2] < 1.0e-6f);

        // MC Airport & Synergy convergence against exact closed forms
        pm = bm_game_shapley_params_default(1u, 6u);
        pm.coop_mode = BM_GAME_SHAPLEY_MC_AIRPORT;
        pm.n_samples = 4096u;
        float phi_mc[6];
        CHECK(bm_cpu_game_shapley_f32(costs, NULL, phi_mc, NULL, NULL, &pm, NULL) == BM_OK);
        CHECK(max_abs_diff(phi_mc, phi_a, 6u) < 0.08);

        pm.coop_mode = BM_GAME_SHAPLEY_MC_SYNERGY;
        pm.synergy_scale = 0.25f;
        CHECK(bm_cpu_game_shapley_f32(costs, NULL, phi_mc, NULL, NULL, &pm, NULL) == BM_OK);
        float wtot = 0.0f;
        for (int i = 0; i < 6; i++) wtot += costs[i];
        for (int i = 0; i < 6; i++) {
            float exact_syn = costs[i] + 0.5f * 0.25f * costs[i] * (wtot - costs[i]);
            // Note: antithetic pair (perm, rev(perm)) evaluates EXACT mean for quadratic synergy!
            CHECK(fabsf(phi_mc[i] - exact_syn) < 1.0e-4f);
        }
    }
}

// ---------------------------------------------------------------------------
// CPU Test 3: 1T == 10T Parity & 4-Thread Concurrent CPU TSan Stress
// ---------------------------------------------------------------------------

typedef struct cpu_tsan_ctx {
    uint32_t worker_id;
} cpu_tsan_ctx;

static void *cpu_tsan_thread(void *arg)
{
    cpu_tsan_ctx *c = (cpu_tsan_ctx *)arg;
    uint32_t rng = 0x99001100u + c->worker_id * 97u;
    const uint32_t ng = 16u, m = 6u, n = 6u;
    float a_m[16 * 36], b_m[16 * 36], xo[16 * 6], yo[16 * 6], mo[16 * 36];
    float x0[16 * 6];
    for (uint32_t i = 0u; i < ng * m * n; i++) {
        a_m[i] = 2.0f * rand_u(&rng) - 1.0f;
        b_m[i] = 2.0f * rand_u(&rng) - 1.0f;
    }
    for (uint32_t i = 0u; i < ng * m; i++) x0[i] = 0.1f + rand_u(&rng);

    bm_game_zerosum_params zp = bm_game_zerosum_params_default(ng, m, n, 32u);
    zp.threads = 2u;
    CHECK(bm_cpu_game_zerosum_f32(a_m, xo, yo, NULL, &zp, NULL) == BM_OK);

    bm_game_qre_params qp = bm_game_qre_params_default(ng, m, n, 8u, 3.0f);
    qp.threads = 2u;
    CHECK(bm_cpu_game_qre_f32(a_m, b_m, xo, yo, NULL, &qp, NULL) == BM_OK);

    bm_game_ce_params cp = bm_game_ce_params_default(ng, m, n, 32u);
    cp.threads = 2u;
    CHECK(bm_cpu_game_ce_f32(a_m, b_m, mo, NULL, &cp, NULL) == BM_OK);

    bm_game_replicator_params rp = bm_game_replicator_params_default(ng, m, 16u, 0.05f);
    rp.threads = 2u;
    CHECK(bm_cpu_game_replicator_f32(a_m, x0, NULL, NULL, NULL, NULL, xo, NULL, NULL, &rp, NULL) == BM_OK);
    return NULL;
}

static void test_cpu_mt_and_tsan(void)
{
    printf("  [cpu] 1T == 10T parity & 4-thread CPU TSan stress...\n");
    uint32_t rng = 0x55AA1950u;
    const uint32_t ng = 32u, m = 8u, n = 8u;
    float a_m[32 * 64], b_m[32 * 64], x1[32 * 8], y1[32 * 8], x10[32 * 8], y10[32 * 8];
    for (uint32_t i = 0u; i < ng * m * n; i++) {
        a_m[i] = 2.0f * rand_u(&rng) - 1.0f;
        b_m[i] = 2.0f * rand_u(&rng) - 1.0f;
    }
    bm_game_zerosum_params zp1 = bm_game_zerosum_params_default(ng, m, n, 64u);
    zp1.threads = 1u;
    bm_game_zerosum_params zp10 = zp1;
    zp10.threads = 0u;
    bm_game_info i1, i10;
    CHECK(bm_cpu_game_zerosum_f32(a_m, x1, y1, NULL, &zp1, &i1) == BM_OK);
    CHECK(bm_cpu_game_zerosum_f32(a_m, x10, y10, NULL, &zp10, &i10) == BM_OK);
    CHECK(memcmp(x1, x10, sizeof x1) == 0);
    CHECK(memcmp(y1, y10, sizeof y1) == 0);
    CHECK(fabs(i1.total_value - i10.total_value) < 1.0e-5);

    pthread_t th[4];
    cpu_tsan_ctx ctxs[4];
    for (uint32_t t = 0u; t < 4u; t++) {
        ctxs[t].worker_id = t;
        pthread_create(&th[t], NULL, cpu_tsan_thread, &ctxs[t]);
    }
    for (uint32_t t = 0u; t < 4u; t++) pthread_join(th[t], NULL);
}

// ---------------------------------------------------------------------------
// Hardware Tests (Metal GPU, Composable _encode, Private Matrix, HETERO, TSan)
// ---------------------------------------------------------------------------

static id<MTLBuffer> alloc_shared(id<MTLDevice> dev, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> alloc_private(id<MTLDevice> dev, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
}

static void blit_copy(id<MTLCommandQueue> q, id<MTLBuffer> src, size_t src_off,
                      id<MTLBuffer> dst, size_t dst_off, size_t len)
{
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:src sourceOffset:src_off toBuffer:dst destinationOffset:dst_off size:len];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
}

static inline bm_game_buf mk_buf(id<MTLBuffer> b, size_t off)
{
    bm_game_buf r = {(__bridge void *)b, off};
    return r;
}

static inline bm_game_buf null_buf(void)
{
    bm_game_buf r = {NULL, 0u};
    return r;
}

static void test_hw_parity_all_tiers(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    printf("  [hw] 1T == 10T == GPU == HETERO == AUTO parity across all 6 pillars & kernel tiers...\n");
    char msg[256] = "";
    bm_gpu_game *g_gpu = NULL, *g_het = NULL, *g_auto = NULL, *g_cpu = NULL;
    CHECK(bm_gpu_game_create((__bridge void *)dev, (__bridge void *)q, BM_GAME_GPU, &g_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_game_create((__bridge void *)dev, (__bridge void *)q, BM_GAME_HETERO, &g_het, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_game_create((__bridge void *)dev, (__bridge void *)q, BM_GAME_AUTO, &g_auto, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_game_create((__bridge void *)dev, (__bridge void *)q, BM_GAME_CPU, &g_cpu, msg, sizeof msg) == BM_OK);
    if (!g_gpu || !g_het || !g_auto || !g_cpu) return;

    uint32_t rng = 0x1950CAFEu;

    // Pillar 1: Zero-Sum across sg16 (odd ng=35, m=12), sg32 (m=24), tg64 (m=40), OMWU & RM+
    {
        const uint32_t dims[3] = {12u, 24u, 40u};
        const uint32_t ngs[3] = {35u, 20u, 12u};
        for (int ti = 0; ti < 3; ti++) {
            uint32_t ng = ngs[ti], m = dims[ti], n = dims[ti];
            for (uint32_t algo = 0u; algo <= 1u; algo++) {
                bm_game_zerosum_params pm = bm_game_zerosum_params_default(ng, m, n, 48u);
                pm.algo = algo;
                id<MTLBuffer> ba = alloc_shared(dev, ng * m * n * 4u);
                id<MTLBuffer> bx = alloc_shared(dev, ng * m * 4u);
                id<MTLBuffer> by = alloc_shared(dev, ng * n * 4u);
                id<MTLBuffer> bd = alloc_shared(dev, ng * 4u * 4u);
                float *ap = (float *)ba.contents;
                for (uint32_t i = 0u; i < ng * m * n; i++) ap[i] = 2.0f * rand_u(&rng) - 1.0f;

                float *cx = (float *)malloc(ng * m * 4u);
                float *cy = (float *)malloc(ng * n * 4u);
                float *cd = (float *)malloc(ng * 4u * 4u);
                bm_game_info ci, gi, hi, ai;
                CHECK(bm_cpu_game_zerosum_f32(ap, cx, cy, cd, &pm, &ci) == BM_OK);

                CHECK(bm_gpu_game_zerosum_f32(g_gpu, mk_buf(ba, 0), mk_buf(bx, 0), mk_buf(by, 0), mk_buf(bd, 0), &pm, &gi) == BM_OK);
                CHECK(max_abs_diff(cx, (float *)bx.contents, ng * m) < 1.0e-5);
                CHECK(max_abs_diff(cy, (float *)by.contents, ng * n) < 1.0e-5);
                CHECK(max_abs_diff(cd, (float *)bd.contents, ng * 4u) < 1.0e-4);
                CHECK(fabs(ci.total_value - gi.total_value) < 1.0e-3);

                CHECK(bm_gpu_game_set_split(g_het, 0.5f) == BM_OK);
                CHECK(bm_gpu_game_zerosum_f32(g_het, mk_buf(ba, 0), mk_buf(bx, 0), mk_buf(by, 0), mk_buf(bd, 0), &pm, &hi) == BM_OK);
                CHECK(max_abs_diff(cx, (float *)bx.contents, ng * m) < 1.0e-5);
                CHECK(max_abs_diff(cy, (float *)by.contents, ng * n) < 1.0e-5);
                CHECK(bm_gpu_game_set_split(g_het, 0.0f) == BM_OK);

                CHECK(bm_gpu_game_zerosum_f32(g_auto, mk_buf(ba, 0), mk_buf(bx, 0), mk_buf(by, 0), mk_buf(bd, 0), &pm, &ai) == BM_OK);
                CHECK(max_abs_diff(cx, (float *)bx.contents, ng * m) < 1.0e-5);
                free(cx); free(cy); free(cd);
            }
        }

        // The AUTO route itself. The GPU arm runs two games per threadgroup of 16 lanes, so a call with few
        // games leaves the device idle: AUTO keeps 16 games and fewer on the CPU (no command buffer at all,
        // gpu_ns == 0) and splits the batch across both engines from 17 games up, which is where the CPU
        // arm's lead stops surviving a loaded machine.
        {
            const uint32_t r_ng[5] = {1u, 16u, 32u, 256u, 4096u};
            const uint32_t r_it[5] = {8192u, 512u, 512u, 512u, 32u};
            const int r_arm[5] = {0, 0, 3, 2, 2}; // 0 CPU, 1 GPU, 2 HETERO split, 3 any GPU work
            for (int ri = 0; ri < 5; ri++) {
                const uint32_t ng = r_ng[ri], m = 8u, n = 8u, it = r_it[ri];
                bm_game_zerosum_params pm = bm_game_zerosum_params_default(ng, m, n, it);
                id<MTLBuffer> ba = alloc_shared(dev, ng * m * n * 4u);
                id<MTLBuffer> bx = alloc_shared(dev, ng * m * 4u);
                id<MTLBuffer> by = alloc_shared(dev, ng * n * 4u);
                float *ap = (float *)ba.contents;
                for (uint32_t i = 0u; i < ng * m * n; i++) ap[i] = 2.0f * rand_u(&rng) - 1.0f;
                float *cx = (float *)malloc(ng * m * 4u);
                float *cy = (float *)malloc(ng * n * 4u);
                bm_game_info ci, ai;
                CHECK(bm_cpu_game_zerosum_f32(ap, cx, cy, NULL, &pm, &ci) == BM_OK);
                bm_game_buf no_diag = {NULL, 0u};
                // The HETERO arm's first call for a shape picks the split, so judge the route on a
                // second call with the split already chosen.
                CHECK(bm_gpu_game_zerosum_f32(g_auto, mk_buf(ba, 0), mk_buf(bx, 0), mk_buf(by, 0),
                                              no_diag, &pm, &ai) == BM_OK);
                memset(&ai, 0, sizeof ai);
                CHECK(bm_gpu_game_zerosum_f32(g_auto, mk_buf(ba, 0), mk_buf(bx, 0), mk_buf(by, 0),
                                              no_diag, &pm, &ai) == BM_OK);
                if (r_arm[ri] == 1) {
                    CHECK(ai.gpu_ns > 0.0);
                    CHECK(ai.gpu_items == ng && ai.cpu_items == 0u);
                } else if (r_arm[ri] == 2) {
                    CHECK(ai.gpu_ns > 0.0);
                    CHECK(ai.gpu_items > 0u && ai.gpu_items < ng && ai.cpu_items > 0u);
                } else if (r_arm[ri] == 3) {
                    CHECK(ai.gpu_ns > 0.0);
                } else {
                    CHECK(ai.gpu_ns == 0.0);
                    CHECK(ai.gpu_items == 0u && ai.cpu_items == ng);
                }
                if (r_arm[ri] == 0) {
                    CHECK(memcmp(cx, bx.contents, ng * m * 4u) == 0);
                    CHECK(memcmp(cy, by.contents, ng * n * 4u) == 0);
                } else {
                    CHECK(max_abs_diff(cx, (float *)bx.contents, ng * m) < 1.0e-5);
                    CHECK(max_abs_diff(cy, (float *)by.contents, ng * n) < 1.0e-5);
                }
                free(cx); free(cy);
            }
        }
    }

    // Pillar 2: CFR+ & DCFR on Kuhn Poker (55 nodes -> solve_128) & 255-node tree (solve_512)
    {
        kuhn_tree kt;
        build_kuhn_poker(&kt);
        const uint32_t ng = 24u;
        id<MTLBuffer> bnm = alloc_shared(dev, 55u * 4u * 4u);
        id<MTLBuffer> bec = alloc_shared(dev, 54u * 4u);
        id<MTLBuffer> bep = alloc_shared(dev, 54u * 4u);
        id<MTLBuffer> blo = alloc_shared(dev, 6u * 4u);
        id<MTLBuffer> bim = alloc_shared(dev, 12u * 4u * 4u);
        id<MTLBuffer> bpy = alloc_shared(dev, ng * 55u * 4u);
        id<MTLBuffer> bso = alloc_shared(dev, ng * 24u * 4u);
        id<MTLBuffer> bdg = alloc_shared(dev, ng * 4u * 4u);
        memcpy(bnm.contents, kt.node_meta, 55u * 4u * 4u);
        memcpy(bec.contents, kt.edge_child, 54u * 4u);
        memcpy(bep.contents, kt.edge_prob, 54u * 4u);
        memcpy(blo.contents, kt.level_off, 6u * 4u);
        memcpy(bim.contents, kt.info_meta, 12u * 4u * 4u);
        float *pyp = (float *)bpy.contents;
        for (uint32_t g = 0u; g < ng; g++) {
            float sc = 1.0f + 0.1f * (float)(g % 5u);
            for (uint32_t v = 0u; v < 55u; v++) pyp[g * 55u + v] = kt.payoffs[v] * sc;
        }
        float *cs = (float *)malloc(ng * 24u * 4u);
        float *cd = (float *)malloc(ng * 4u * 4u);
        for (uint32_t algo = 0u; algo <= 1u; algo++) {
            bm_game_cfr_params pm = bm_game_cfr_params_default(ng, 55u, 54u, 5u, 12u, 24u, 200u);
            pm.algo = algo;
            bm_game_info ci, gi, hi;
            CHECK(bm_cpu_game_cfr_f32(kt.node_meta, kt.edge_child, kt.edge_prob,
                                      kt.level_off, kt.info_meta, pyp, cs, cd, &pm, &ci) == BM_OK);
            CHECK(bm_gpu_game_cfr_f32(g_gpu, mk_buf(bnm, 0), mk_buf(bec, 0), mk_buf(bep, 0),
                                      mk_buf(blo, 0), mk_buf(bim, 0), mk_buf(bpy, 0),
                                      mk_buf(bso, 0), mk_buf(bdg, 0), &pm, &gi) == BM_OK);
            CHECK(max_abs_diff(cs, (float *)bso.contents, ng * 24u) < 1.0e-5);
            CHECK(max_abs_diff(cd, (float *)bdg.contents, ng * 4u) < 1.0e-4);

            CHECK(bm_gpu_game_set_split(g_het, 0.5f) == BM_OK);
            CHECK(bm_gpu_game_cfr_f32(g_het, mk_buf(bnm, 0), mk_buf(bec, 0), mk_buf(bep, 0),
                                      mk_buf(blo, 0), mk_buf(bim, 0), mk_buf(bpy, 0),
                                      mk_buf(bso, 0), mk_buf(bdg, 0), &pm, &hi) == BM_OK);
            CHECK(max_abs_diff(cs, (float *)bso.contents, ng * 24u) < 1.0e-5);
            CHECK(bm_gpu_game_set_split(g_het, 0.0f) == BM_OK);
        }
        free(cs); free(cd);

        // Large 255-node tree -> exercises k_cfr_solve_512 tier!
        uint32_t nm2[512 * 4], ec2[512], lo2[33], im2[256 * 4];
        float ep2[512];
        uint32_t nn2 = 0, ne2 = 0, nl2 = 0, ni2 = 0, ta2 = 0;
        build_balanced_tree(8u, nm2, ec2, ep2, lo2, im2, &nn2, &ne2, &nl2, &ni2, &ta2);
        CHECK(nn2 == 255u && ta2 <= 512u);
        id<MTLBuffer> bnm2 = alloc_shared(dev, nn2 * 4u * 4u);
        id<MTLBuffer> bec2 = alloc_shared(dev, ne2 * 4u);
        id<MTLBuffer> bep2 = alloc_shared(dev, ne2 * 4u);
        id<MTLBuffer> blo2 = alloc_shared(dev, (nl2 + 1u) * 4u);
        id<MTLBuffer> bim2 = alloc_shared(dev, ni2 * 4u * 4u);
        id<MTLBuffer> bpy2 = alloc_shared(dev, 8u * nn2 * 4u);
        id<MTLBuffer> bso2 = alloc_shared(dev, 8u * ta2 * 4u);
        memcpy(bnm2.contents, nm2, nn2 * 4u * 4u);
        memcpy(bec2.contents, ec2, ne2 * 4u);
        memcpy(bep2.contents, ep2, ne2 * 4u);
        memcpy(blo2.contents, lo2, (nl2 + 1u) * 4u);
        memcpy(bim2.contents, im2, ni2 * 4u * 4u);
        float *py2 = (float *)bpy2.contents;
        for (uint32_t i = 0u; i < 8u * nn2; i++) py2[i] = 2.0f * rand_u(&rng) - 1.0f;
        float *cs2 = (float *)malloc(8u * ta2 * 4u);
        bm_game_cfr_params pm2 = bm_game_cfr_params_default(8u, nn2, ne2, nl2, ni2, ta2, 32u);
        CHECK(bm_cpu_game_cfr_f32(nm2, ec2, ep2, lo2, im2, py2, cs2, NULL, &pm2, NULL) == BM_OK);
        CHECK(bm_gpu_game_cfr_f32(g_gpu, mk_buf(bnm2, 0), mk_buf(bec2, 0), mk_buf(bep2, 0),
                                  mk_buf(blo2, 0), mk_buf(bim2, 0), mk_buf(bpy2, 0),
                                  mk_buf(bso2, 0), null_buf(), &pm2, NULL) == BM_OK);
        CHECK(max_abs_diff(cs2, (float *)bso2.contents, 8u * ta2) < 1.0e-5);
        free(cs2);
    }

    // Pillar 3: QRE across sg32 (m<n 12x16, m>n 16x12) & tg64 (40x40)
    {
        const uint32_t ms[3] = {12u, 16u, 40u};
        const uint32_t ns[3] = {16u, 12u, 40u};
        const uint32_t ngs[3] = {24u, 24u, 8u};
        for (int ti = 0; ti < 3; ti++) {
            uint32_t ng = ngs[ti], m = ms[ti], n = ns[ti];
            bm_game_qre_params pm = bm_game_qre_params_default(ng, m, n, 12u, 3.0f);
            id<MTLBuffer> ba = alloc_shared(dev, ng * m * n * 4u);
            id<MTLBuffer> bb = alloc_shared(dev, ng * m * n * 4u);
            id<MTLBuffer> bx = alloc_shared(dev, ng * m * 4u);
            id<MTLBuffer> by = alloc_shared(dev, ng * n * 4u);
            id<MTLBuffer> bd = alloc_shared(dev, ng * 4u * 4u);
            float *ap = (float *)ba.contents, *bp = (float *)bb.contents;
            for (uint32_t i = 0u; i < ng * m * n; i++) {
                ap[i] = 2.0f * rand_u(&rng) - 1.0f;
                bp[i] = 2.0f * rand_u(&rng) - 1.0f;
            }
            float *cx = (float *)malloc(ng * m * 4u);
            float *cy = (float *)malloc(ng * n * 4u);
            float *cd = (float *)malloc(ng * 4u * 4u);
            CHECK(bm_cpu_game_qre_f32(ap, bp, cx, cy, cd, &pm, NULL) == BM_OK);
            CHECK(bm_gpu_game_qre_f32(g_gpu, mk_buf(ba, 0), mk_buf(bb, 0), mk_buf(bx, 0), mk_buf(by, 0), mk_buf(bd, 0), &pm, NULL) == BM_OK);
            CHECK(max_abs_diff(cx, (float *)bx.contents, ng * m) < 1.0e-5);
            CHECK(max_abs_diff(cy, (float *)by.contents, ng * n) < 1.0e-5);

            CHECK(bm_gpu_game_set_split(g_het, 0.5f) == BM_OK);
            CHECK(bm_gpu_game_qre_f32(g_het, mk_buf(ba, 0), mk_buf(bb, 0), mk_buf(bx, 0), mk_buf(by, 0), mk_buf(bd, 0), &pm, NULL) == BM_OK);
            CHECK(max_abs_diff(cx, (float *)bx.contents, ng * m) < 1.0e-5);
            CHECK(bm_gpu_game_set_split(g_het, 0.0f) == BM_OK);
            free(cx); free(cy); free(cd);
        }
    }

    // Pillar 4: CE across ce_pdhg_24 (12x12 w=1.0), ce_gen PDHG (28x28), CCE_PDHG, SWAP_RM
    {
        const uint32_t ms[4] = {12u, 28u, 10u, 8u};
        const uint32_t algos[4] = {BM_GAME_CE_PDHG, BM_GAME_CE_PDHG, BM_GAME_CE_CCE_PDHG, BM_GAME_CE_SWAP_RM};
        const float wws[4] = {1.0f, 0.0f, 0.5f, 0.0f};
        for (int ti = 0; ti < 4; ti++) {
            uint32_t ng = 12u, m = ms[ti], n = ms[ti];
            bm_game_ce_params pm = bm_game_ce_params_default(ng, m, n, 64u);
            pm.algo = algos[ti];
            pm.welfare_weight = wws[ti];
            pm.flags = BM_GAME_CE_FLAG_FIXED_ITERS;
            id<MTLBuffer> ba = alloc_shared(dev, ng * m * n * 4u);
            id<MTLBuffer> bb = alloc_shared(dev, ng * m * n * 4u);
            id<MTLBuffer> bm = alloc_shared(dev, ng * m * n * 4u);
            id<MTLBuffer> bd = alloc_shared(dev, ng * 4u * 4u);
            float *ap = (float *)ba.contents, *bp = (float *)bb.contents;
            for (uint32_t i = 0u; i < ng * m * n; i++) {
                ap[i] = 2.0f * rand_u(&rng) - 1.0f;
                bp[i] = 2.0f * rand_u(&rng) - 1.0f;
            }
            float *cm = (float *)malloc(ng * m * n * 4u);
            float *cd = (float *)malloc(ng * 4u * 4u);
            CHECK(bm_cpu_game_ce_f32(ap, bp, cm, cd, &pm, NULL) == BM_OK);
            CHECK(bm_gpu_game_ce_f32(g_gpu, mk_buf(ba, 0), mk_buf(bb, 0), mk_buf(bm, 0), mk_buf(bd, 0), &pm, NULL) == BM_OK);
            CHECK(max_abs_diff(cm, (float *)bm.contents, ng * m * n) < 1.0e-5);
            CHECK(max_abs_diff(cd, (float *)bd.contents, ng * 4u) < 1.0e-4);

            CHECK(bm_gpu_game_set_split(g_het, 0.5f) == BM_OK);
            CHECK(bm_gpu_game_ce_f32(g_het, mk_buf(ba, 0), mk_buf(bb, 0), mk_buf(bm, 0), mk_buf(bd, 0), &pm, NULL) == BM_OK);
            CHECK(max_abs_diff(cm, (float *)bm.contents, ng * m * n) < 1.0e-5);
            CHECK(bm_gpu_game_set_split(g_het, 0.0f) == BM_OK);
            free(cm); free(cd);
        }
    }

    // Pillar 5: Replicator across sym_sg16 (odd ng=35, m=12, mut=0 & 0.05), sym_sg32 (m=24),
    //           rep_gen (m=40), and asymmetric + matrix Q1/Q2
    {
        const uint32_t ms[3] = {12u, 24u, 40u};
        const uint32_t ngs[3] = {35u, 16u, 12u};
        for (int ti = 0; ti < 3; ti++) {
            uint32_t ng = ngs[ti], m = ms[ti];
            for (int mut_i = 0; mut_i < 2; mut_i++) {
                bm_game_replicator_params pm = bm_game_replicator_params_default(ng, m, 32u, 0.05f);
                pm.mut_rate = mut_i ? 0.05f : 0.0f;
                id<MTLBuffer> ba = alloc_shared(dev, ng * m * m * 4u);
                id<MTLBuffer> bx0 = alloc_shared(dev, ng * m * 4u);
                id<MTLBuffer> bxo = alloc_shared(dev, ng * m * 4u);
                id<MTLBuffer> bdg = alloc_shared(dev, ng * 4u * 4u);
                float *ap = (float *)ba.contents, *x0p = (float *)bx0.contents;
                for (uint32_t i = 0u; i < ng * m * m; i++) ap[i] = 2.0f * rand_u(&rng) - 1.0f;
                for (uint32_t i = 0u; i < ng * m; i++) x0p[i] = 0.1f + rand_u(&rng);
                float *cx = (float *)malloc(ng * m * 4u);
                float *cd = (float *)malloc(ng * 4u * 4u);
                CHECK(bm_cpu_game_replicator_f32(ap, x0p, NULL, NULL, NULL, NULL, cx, NULL, cd, &pm, NULL) == BM_OK);
                CHECK(bm_gpu_game_replicator_f32(g_gpu, mk_buf(ba, 0), mk_buf(bx0, 0), null_buf(), null_buf(),
                                                 null_buf(), null_buf(), mk_buf(bxo, 0), null_buf(), mk_buf(bdg, 0), &pm, NULL) == BM_OK);
                CHECK(max_abs_diff(cx, (float *)bxo.contents, ng * m) < 1.0e-5);
                CHECK(max_abs_diff(cd, (float *)bdg.contents, ng * 4u) < 1.0e-4);
                free(cx); free(cd);
            }
        }
        // Asymmetric + row-stochastic Q1, Q2
        uint32_t ng = 12u, m = 8u, n = 10u;
        bm_game_replicator_params pm = bm_game_replicator_params_default(ng, m, 24u, 0.04f);
        pm.n = n; pm.rep_mode = BM_GAME_REP_ASYMMETRIC;
        id<MTLBuffer> ba = alloc_shared(dev, ng * m * n * 4u);
        id<MTLBuffer> bb = alloc_shared(dev, ng * m * n * 4u);
        id<MTLBuffer> bx0 = alloc_shared(dev, ng * m * 4u);
        id<MTLBuffer> by0 = alloc_shared(dev, ng * n * 4u);
        id<MTLBuffer> bq1 = alloc_shared(dev, ng * m * m * 4u);
        id<MTLBuffer> bq2 = alloc_shared(dev, ng * n * n * 4u);
        id<MTLBuffer> bxo = alloc_shared(dev, ng * m * 4u);
        id<MTLBuffer> byo = alloc_shared(dev, ng * n * 4u);
        float *ap = (float *)ba.contents, *bp = (float *)bb.contents;
        float *x0p = (float *)bx0.contents, *y0p = (float *)by0.contents;
        float *q1p = (float *)bq1.contents, *q2p = (float *)bq2.contents;
        for (uint32_t i = 0u; i < ng * m * n; i++) {
            ap[i] = 2.0f * rand_u(&rng) - 1.0f;
            bp[i] = 2.0f * rand_u(&rng) - 1.0f;
        }
        for (uint32_t i = 0u; i < ng * m; i++) x0p[i] = 0.2f + rand_u(&rng);
        for (uint32_t i = 0u; i < ng * n; i++) y0p[i] = 0.2f + rand_u(&rng);
        for (uint32_t g = 0u; g < ng; g++) {
            for (uint32_t r = 0u; r < m; r++) {
                float rs = 0.0f;
                for (uint32_t c = 0u; c < m; c++) {
                    float v = (r == c ? 0.9f : 0.01f) + 0.01f * rand_u(&rng);
                    q1p[g * m * m + r * m + c] = v; rs += v;
                }
                for (uint32_t c = 0u; c < m; c++) q1p[g * m * m + r * m + c] /= rs;
            }
            for (uint32_t r = 0u; r < n; r++) {
                float rs = 0.0f;
                for (uint32_t c = 0u; c < n; c++) {
                    float v = (r == c ? 0.9f : 0.01f) + 0.01f * rand_u(&rng);
                    q2p[g * n * n + r * n + c] = v; rs += v;
                }
                for (uint32_t c = 0u; c < n; c++) q2p[g * n * n + r * n + c] /= rs;
            }
        }
        float *cx = (float *)malloc(ng * m * 4u), *cy = (float *)malloc(ng * n * 4u);
        CHECK(bm_cpu_game_replicator_f32(ap, x0p, bp, y0p, q1p, q2p, cx, cy, NULL, &pm, NULL) == BM_OK);
        CHECK(bm_gpu_game_replicator_f32(g_gpu, mk_buf(ba, 0), mk_buf(bx0, 0), mk_buf(bb, 0), mk_buf(by0, 0),
                                         mk_buf(bq1, 0), mk_buf(bq2, 0), mk_buf(bxo, 0), mk_buf(byo, 0), null_buf(), &pm, NULL) == BM_OK);
        CHECK(max_abs_diff(cx, (float *)bxo.contents, ng * m) < 1.0e-5);
        CHECK(max_abs_diff(cy, (float *)byo.contents, ng * n) < 1.0e-5);
        free(cx); free(cy);
    }

    // Pillar 6: Exact Shapley (n=3 < 5 & n=12 >= 5) AND Bit-Identical CPU == GPU Philox4x32-10 MC!
    {
        const uint32_t nps[2] = {3u, 12u};
        for (int ti = 0; ti < 2; ti++) {
            uint32_t ng = 16u, np = nps[ti], nc = 1u << np;
            bm_game_shapley_params pm = bm_game_shapley_params_default(ng, np);
            id<MTLBuffer> bv = alloc_shared(dev, ng * nc * 4u);
            id<MTLBuffer> bp = alloc_shared(dev, ng * np * 4u);
            id<MTLBuffer> bb = alloc_shared(dev, ng * np * 4u);
            id<MTLBuffer> bd = alloc_shared(dev, ng * 4u * 4u);
            float *vp = (float *)bv.contents;
            for (uint32_t i = 0u; i < ng * nc; i++) vp[i] = 100.0f + 5.0f * rand_u(&rng);
            float *cp = (float *)malloc(ng * np * 4u);
            float *cb = (float *)malloc(ng * np * 4u);
            float *cd = (float *)malloc(ng * 4u * 4u);
            CHECK(bm_cpu_game_shapley_f32(vp, NULL, cp, cb, cd, &pm, NULL) == BM_OK);
            CHECK(bm_gpu_game_shapley_f32(g_gpu, mk_buf(bv, 0), null_buf(), mk_buf(bp, 0), mk_buf(bb, 0), mk_buf(bd, 0), &pm, NULL) == BM_OK);
            CHECK(max_abs_diff(cp, (float *)bp.contents, ng * np) < 1.0e-5);
            CHECK(max_abs_diff(cb, (float *)bb.contents, ng * np) < 1.0e-5);
            CHECK(max_abs_diff(cd, (float *)bd.contents, ng * 4u) < 1.0e-4);
            free(cp); free(cb); free(cd);
        }

        // Deterministic BIT-IDENTICAL CPU == GPU == HETERO Philox4x32-10 MC across all 3 structured modes!
        for (uint32_t cm = BM_GAME_SHAPLEY_MC_AIRPORT; cm <= BM_GAME_SHAPLEY_MC_SYNERGY; cm++) {
            uint32_t ng = 16u, np = 32u;
            bm_game_shapley_params pm = bm_game_shapley_params_default(ng, np);
            pm.coop_mode = cm;
            pm.n_samples = 96u;
            pm.seed = 0xDEADBEEF19500000ull + cm;
            id<MTLBuffer> bw = alloc_shared(dev, ng * np * 4u);
            id<MTLBuffer> bax = alloc_shared(dev, ng * 4u);
            id<MTLBuffer> bp = alloc_shared(dev, ng * np * 4u);
            id<MTLBuffer> bb = alloc_shared(dev, ng * np * 4u);
            float *wp = (float *)bw.contents, *axp = (float *)bax.contents;
            for (uint32_t i = 0u; i < ng * np; i++) wp[i] = 0.5f + 3.0f * rand_u(&rng);
            for (uint32_t g = 0u; g < ng; g++) axp[g] = 15.0f + 5.0f * rand_u(&rng);
            float *cp = (float *)malloc(ng * np * 4u), *cb = (float *)malloc(ng * np * 4u);
            CHECK(bm_cpu_game_shapley_f32(wp, cm == BM_GAME_SHAPLEY_MC_VOTING ? axp : NULL, cp, cb, NULL, &pm, NULL) == BM_OK);
            CHECK(bm_gpu_game_shapley_f32(g_gpu, mk_buf(bw, 0),
                                          cm == BM_GAME_SHAPLEY_MC_VOTING ? mk_buf(bax, 0) : null_buf(),
                                          mk_buf(bp, 0), mk_buf(bb, 0), null_buf(), &pm, NULL) == BM_OK);
            CHECK(memcmp(cp, bp.contents, ng * np * 4u) == 0);
            CHECK(memcmp(cb, bb.contents, ng * np * 4u) == 0);

            CHECK(bm_gpu_game_set_split(g_het, 0.5f) == BM_OK);
            CHECK(bm_gpu_game_shapley_f32(g_het, mk_buf(bw, 0),
                                          cm == BM_GAME_SHAPLEY_MC_VOTING ? mk_buf(bax, 0) : null_buf(),
                                          mk_buf(bp, 0), mk_buf(bb, 0), null_buf(), &pm, NULL) == BM_OK);
            CHECK(memcmp(cp, bp.contents, ng * np * 4u) == 0);
            CHECK(memcmp(cb, bb.contents, ng * np * 4u) == 0);
            CHECK(bm_gpu_game_set_split(g_het, 0.0f) == BM_OK);
            free(cp); free(cb);
        }
    }

    bm_gpu_game_free(g_gpu);
    bm_gpu_game_free(g_het);
    bm_gpu_game_free(g_auto);
    bm_gpu_game_free(g_cpu);
}

static void test_hw_private_and_validation(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    printf("  [hw] check_range before CPU, 4-mode MTLStorageModePrivate & NONFINITE > RANGE...\n");
    bm_gpu_game *g_gpu = NULL, *g_het = NULL, *g_auto = NULL, *g_cpu = NULL;
    CHECK(bm_gpu_game_create((__bridge void *)dev, (__bridge void *)q, BM_GAME_GPU, &g_gpu, NULL, 0) == BM_OK);
    CHECK(bm_gpu_game_create((__bridge void *)dev, (__bridge void *)q, BM_GAME_HETERO, &g_het, NULL, 0) == BM_OK);
    CHECK(bm_gpu_game_create((__bridge void *)dev, (__bridge void *)q, BM_GAME_AUTO, &g_auto, NULL, 0) == BM_OK);
    CHECK(bm_gpu_game_create((__bridge void *)dev, (__bridge void *)q, BM_GAME_CPU, &g_cpu, NULL, 0) == BM_OK);

    // 1. check_range BEFORE eff == BM_GAME_CPU (undersized & misaligned offset rejected)
    bm_game_zerosum_params zp = bm_game_zerosum_params_default(4u, 4u, 4u, 16u);
    id<MTLBuffer> tiny = alloc_shared(dev, 16u);
    id<MTLBuffer> ok_a = alloc_shared(dev, 4u * 16u * 4u);
    id<MTLBuffer> ok_x = alloc_shared(dev, 4u * 4u * 4u);
    id<MTLBuffer> ok_y = alloc_shared(dev, 4u * 4u * 4u);
    CHECK(bm_gpu_game_zerosum_f32(g_cpu, mk_buf(tiny, 0), mk_buf(ok_x, 0), mk_buf(ok_y, 0), null_buf(), &zp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_game_zerosum_f32(g_cpu, mk_buf(ok_a, 2), mk_buf(ok_x, 0), mk_buf(ok_y, 0), null_buf(), &zp, NULL) == BM_ERR_ARG);

    // 2. 4-mode MTLStorageModePrivate matrix
    id<MTLBuffer> pa = alloc_private(dev, 4u * 16u * 4u);
    id<MTLBuffer> px = alloc_private(dev, 4u * 4u * 4u);
    id<MTLBuffer> py = alloc_private(dev, 4u * 4u * 4u);
    for (int i = 0; i < 64; i++) ((float *)ok_a.contents)[i] = (float)(i % 3) - 1.0f;
    blit_copy(q, ok_a, 0u, pa, 0u, 64u * 4u);

    CHECK(bm_gpu_game_zerosum_f32(g_cpu, mk_buf(pa, 0), mk_buf(px, 0), mk_buf(py, 0), null_buf(), &zp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_game_zerosum_f32(g_het, mk_buf(pa, 0), mk_buf(px, 0), mk_buf(py, 0), null_buf(), &zp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_game_zerosum_f32(g_gpu, mk_buf(pa, 0), mk_buf(px, 0), mk_buf(py, 0), null_buf(), &zp, NULL) == BM_OK);
    CHECK(bm_gpu_game_zerosum_f32(g_auto, mk_buf(pa, 0), mk_buf(px, 0), mk_buf(py, 0), null_buf(), &zp, NULL) == BM_OK);

    // 3. Private-buffer NONFINITE > RANGE with info == NULL (Replicator: game 0 RANGE, game 1 NONFINITE!)
    bm_game_replicator_params rp = bm_game_replicator_params_default(2u, 4u, 8u, 0.05f);
    id<MTLBuffer> s_ra = alloc_shared(dev, 2u * 16u * 4u);
    id<MTLBuffer> s_rx = alloc_shared(dev, 2u * 4u * 4u);
    id<MTLBuffer> p_ra = alloc_private(dev, 2u * 16u * 4u);
    id<MTLBuffer> p_rx = alloc_private(dev, 2u * 4u * 4u);
    id<MTLBuffer> p_ro = alloc_private(dev, 2u * 4u * 4u);
    memset(s_ra.contents, 0, 2u * 16u * 4u);
    float *rxp = (float *)s_rx.contents;
    rxp[0] = -0.5f; rxp[1] = 0.5f; rxp[2] = 0.5f; rxp[3] = 0.5f; // RANGE
    rxp[4] = 0.25f; rxp[5] = 0.25f; rxp[6] = 0.25f; rxp[7] = 0.25f;
    blit_copy(q, s_ra, 0u, p_ra, 0u, 32u * 4u);
    blit_copy(q, s_rx, 0u, p_rx, 0u, 8u * 4u);
    CHECK(bm_gpu_game_replicator_f32(g_gpu, mk_buf(p_ra, 0), mk_buf(p_rx, 0), null_buf(), null_buf(),
                                     null_buf(), null_buf(), mk_buf(p_ro, 0), null_buf(), null_buf(), &rp, NULL) == BM_ERR_RANGE);
    rxp[7] = NAN; // Now game 0 = RANGE, game 1 = NONFINITE -> must return NONFINITE!
    blit_copy(q, s_rx, 0u, p_rx, 0u, 8u * 4u);
    CHECK(bm_gpu_game_replicator_f32(g_gpu, mk_buf(p_ra, 0), mk_buf(p_rx, 0), null_buf(), null_buf(),
                                     null_buf(), null_buf(), mk_buf(p_ro, 0), null_buf(), null_buf(), &rp, NULL) == BM_ERR_NONFINITE);

    bm_gpu_game_free(g_gpu);
    bm_gpu_game_free(g_het);
    bm_gpu_game_free(g_auto);
    bm_gpu_game_free(g_cpu);
}

static void check_canaries(id<MTLBuffer> buf, size_t off, size_t len)
{
    const uint8_t *raw = (const uint8_t *)buf.contents;
    for (size_t i = 0u; i < off; i++) CHECK(raw[i] == 0xA5u);
    for (size_t i = off + len; i < buf.length; i++) CHECK(raw[i] == 0xA5u);
}

static void test_hw_encode_chain_and_canaries(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    printf("  [hw] single-CB 6x _encode composition at off4=4u with 0xA5 canaries & 8 concurrent CBs...\n");
    bm_gpu_game *g_gpu = NULL;
    CHECK(bm_gpu_game_create((__bridge void *)dev, (__bridge void *)q, BM_GAME_GPU, &g_gpu, NULL, 0) == BM_OK);
    const size_t off4 = 4u, guard = 64u;

    // Allocate all 6 pillars' output + summary buffers with 0xA5 sentinel padding.
    id<MTLBuffer> zs_a = alloc_shared(dev, off4 + 4u * 16u * 4u + guard);
    id<MTLBuffer> zs_x = alloc_shared(dev, off4 + 4u * 4u * 4u + guard);
    id<MTLBuffer> zs_y = alloc_shared(dev, off4 + 4u * 4u * 4u + guard);
    id<MTLBuffer> zs_s = alloc_shared(dev, off4 + BM_GAME_SUMMARY_WORDS * 4u + guard);
    memset(zs_x.contents, 0xA5, zs_x.length);
    memset(zs_y.contents, 0xA5, zs_y.length);
    memset(zs_s.contents, 0xA5, zs_s.length);
    for (int i = 0; i < 64; i++) ((float *)((uint8_t *)zs_a.contents + off4))[i] = (float)((i * 7) % 11) - 5.0f;

    kuhn_tree kt;
    build_kuhn_poker(&kt);
    id<MTLBuffer> cf_nm = alloc_shared(dev, off4 + 55u * 4u * 4u + guard);
    id<MTLBuffer> cf_ec = alloc_shared(dev, off4 + 54u * 4u + guard);
    id<MTLBuffer> cf_ep = alloc_shared(dev, off4 + 54u * 4u + guard);
    id<MTLBuffer> cf_lo = alloc_shared(dev, off4 + 6u * 4u + guard);
    id<MTLBuffer> cf_im = alloc_shared(dev, off4 + 12u * 4u * 4u + guard);
    id<MTLBuffer> cf_py = alloc_shared(dev, off4 + 2u * 55u * 4u + guard);
    id<MTLBuffer> cf_so = alloc_shared(dev, off4 + 2u * 24u * 4u + guard);
    id<MTLBuffer> cf_sm = alloc_shared(dev, off4 + BM_GAME_SUMMARY_WORDS * 4u + guard);
    memcpy((uint8_t *)cf_nm.contents + off4, kt.node_meta, 55u * 4u * 4u);
    memcpy((uint8_t *)cf_ec.contents + off4, kt.edge_child, 54u * 4u);
    memcpy((uint8_t *)cf_ep.contents + off4, kt.edge_prob, 54u * 4u);
    memcpy((uint8_t *)cf_lo.contents + off4, kt.level_off, 6u * 4u);
    memcpy((uint8_t *)cf_im.contents + off4, kt.info_meta, 12u * 4u * 4u);
    memcpy((uint8_t *)cf_py.contents + off4, kt.payoffs, 55u * 4u);
    memcpy((uint8_t *)cf_py.contents + off4 + 55u * 4u, kt.payoffs, 55u * 4u);
    memset(cf_so.contents, 0xA5, cf_so.length);
    memset(cf_sm.contents, 0xA5, cf_sm.length);

    id<MTLBuffer> qr_a = alloc_shared(dev, off4 + 4u * 16u * 4u + guard);
    id<MTLBuffer> qr_b = alloc_shared(dev, off4 + 4u * 16u * 4u + guard);
    id<MTLBuffer> qr_x = alloc_shared(dev, off4 + 4u * 4u * 4u + guard);
    id<MTLBuffer> qr_y = alloc_shared(dev, off4 + 4u * 4u * 4u + guard);
    id<MTLBuffer> qr_s = alloc_shared(dev, off4 + BM_GAME_SUMMARY_WORDS * 4u + guard);
    for (int i = 0; i < 64; i++) {
        ((float *)((uint8_t *)qr_a.contents + off4))[i] = 0.2f * (float)(i % 5);
        ((float *)((uint8_t *)qr_b.contents + off4))[i] = 0.2f * (float)((i * 3) % 5);
    }
    memset(qr_x.contents, 0xA5, qr_x.length);
    memset(qr_y.contents, 0xA5, qr_y.length);
    memset(qr_s.contents, 0xA5, qr_s.length);

    id<MTLBuffer> ce_m = alloc_shared(dev, off4 + 4u * 16u * 4u + guard);
    id<MTLBuffer> ce_s = alloc_shared(dev, off4 + BM_GAME_SUMMARY_WORDS * 4u + guard);
    memset(ce_m.contents, 0xA5, ce_m.length);
    memset(ce_s.contents, 0xA5, ce_s.length);

    id<MTLBuffer> rp_x0 = alloc_shared(dev, off4 + 4u * 4u * 4u + guard);
    id<MTLBuffer> rp_xo = alloc_shared(dev, off4 + 4u * 4u * 4u + guard);
    id<MTLBuffer> rp_s = alloc_shared(dev, off4 + BM_GAME_SUMMARY_WORDS * 4u + guard);
    for (int i = 0; i < 16; i++) ((float *)((uint8_t *)rp_x0.contents + off4))[i] = 0.25f;
    memset(rp_xo.contents, 0xA5, rp_xo.length);
    memset(rp_s.contents, 0xA5, rp_s.length);

    id<MTLBuffer> sh_v = alloc_shared(dev, off4 + 4u * 64u * 4u + guard);
    id<MTLBuffer> sh_p = alloc_shared(dev, off4 + 4u * 6u * 4u + guard);
    id<MTLBuffer> sh_b = alloc_shared(dev, off4 + 4u * 6u * 4u + guard);
    id<MTLBuffer> sh_s = alloc_shared(dev, off4 + BM_GAME_SUMMARY_WORDS * 4u + guard);
    for (int i = 0; i < 256; i++) ((float *)((uint8_t *)sh_v.contents + off4))[i] = (float)(i & 63);
    memset(sh_p.contents, 0xA5, sh_p.length);
    memset(sh_b.contents, 0xA5, sh_b.length);
    memset(sh_s.contents, 0xA5, sh_s.length);

    bm_game_zerosum_params zp = bm_game_zerosum_params_default(4u, 4u, 4u, 32u);
    bm_game_cfr_params cp = bm_game_cfr_params_default(2u, 55u, 54u, 5u, 12u, 24u, 64u);
    bm_game_qre_params qp = bm_game_qre_params_default(4u, 4u, 4u, 8u, 3.0f);
    bm_game_ce_params cep = bm_game_ce_params_default(4u, 4u, 4u, 32u);
    bm_game_replicator_params rpp = bm_game_replicator_params_default(4u, 4u, 16u, 0.05f);
    bm_game_shapley_params shp = bm_game_shapley_params_default(4u, 6u);

    // Encode all 6 APIs + verify pre-encoder atomicity on an invalid call in the SAME CB!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    // Pre-encoder atomicity: overlapping buffers must fail BEFORE opening encoder!
    CHECK(bm_gpu_game_zerosum_f32_encode(g_gpu, (__bridge void *)cb, mk_buf(zs_a, off4), mk_buf(zs_a, off4),
                                         mk_buf(zs_y, off4), null_buf(), null_buf(), &zp) == BM_ERR_ARG);
    CHECK(bm_gpu_game_zerosum_f32_encode(g_gpu, (__bridge void *)cb, mk_buf(zs_a, off4), mk_buf(zs_x, off4),
                                         mk_buf(zs_y, off4), null_buf(), mk_buf(zs_s, off4), &zp) == BM_OK);
    CHECK(bm_gpu_game_cfr_f32_encode(g_gpu, (__bridge void *)cb, mk_buf(cf_nm, off4), mk_buf(cf_ec, off4),
                                     mk_buf(cf_ep, off4), mk_buf(cf_lo, off4), mk_buf(cf_im, off4),
                                     mk_buf(cf_py, off4), mk_buf(cf_so, off4), null_buf(),
                                     mk_buf(cf_sm, off4), &cp) == BM_OK);
    CHECK(bm_gpu_game_qre_f32_encode(g_gpu, (__bridge void *)cb, mk_buf(qr_a, off4), mk_buf(qr_b, off4),
                                     mk_buf(qr_x, off4), mk_buf(qr_y, off4), null_buf(),
                                     mk_buf(qr_s, off4), &qp) == BM_OK);
    CHECK(bm_gpu_game_ce_f32_encode(g_gpu, (__bridge void *)cb, mk_buf(qr_a, off4), mk_buf(qr_b, off4),
                                    mk_buf(ce_m, off4), null_buf(), mk_buf(ce_s, off4), &cep) == BM_OK);
    CHECK(bm_gpu_game_replicator_f32_encode(g_gpu, (__bridge void *)cb, mk_buf(qr_a, off4), mk_buf(rp_x0, off4),
                                            null_buf(), null_buf(), null_buf(), null_buf(),
                                            mk_buf(rp_xo, off4), null_buf(), null_buf(),
                                            mk_buf(rp_s, off4), &rpp) == BM_OK);
    CHECK(bm_gpu_game_shapley_f32_encode(g_gpu, (__bridge void *)cb, mk_buf(sh_v, off4), null_buf(),
                                         mk_buf(sh_p, off4), mk_buf(sh_b, off4), null_buf(),
                                         mk_buf(sh_s, off4), &shp) == BM_OK);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Check every canary and every 12-word summary buffer status == 0.0f!
    check_canaries(zs_x, off4, 4u * 4u * 4u);
    check_canaries(zs_y, off4, 4u * 4u * 4u);
    check_canaries(zs_s, off4, BM_GAME_SUMMARY_WORDS * 4u);
    check_canaries(cf_so, off4, 2u * 24u * 4u);
    check_canaries(cf_sm, off4, BM_GAME_SUMMARY_WORDS * 4u);
    check_canaries(qr_x, off4, 4u * 4u * 4u);
    check_canaries(qr_y, off4, 4u * 4u * 4u);
    check_canaries(qr_s, off4, BM_GAME_SUMMARY_WORDS * 4u);
    check_canaries(ce_m, off4, 4u * 16u * 4u);
    check_canaries(ce_s, off4, BM_GAME_SUMMARY_WORDS * 4u);
    check_canaries(rp_xo, off4, 4u * 4u * 4u);
    check_canaries(rp_s, off4, BM_GAME_SUMMARY_WORDS * 4u);
    check_canaries(sh_p, off4, 4u * 6u * 4u);
    check_canaries(sh_b, off4, 4u * 6u * 4u);
    check_canaries(sh_s, off4, BM_GAME_SUMMARY_WORDS * 4u);

    id<MTLBuffer> sums[6] = {zs_s, cf_sm, qr_s, ce_s, rp_s, sh_s};
    for (int i = 0; i < 6; i++) {
        const float *sf = (const float *)((const uint8_t *)sums[i].contents + off4);
        const uint32_t *su = (const uint32_t *)((const uint8_t *)sums[i].contents + off4);
        CHECK(sf[3] == 0.0f);
        CHECK(su[4] >= 2u);
        CHECK(su[11] == 0u);
    }

    // 8 concurrent in-flight CBs sharing g_gpu
    NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray arrayWithCapacity:8];
    id<MTLBuffer> oxs[8], oys[8];
    for (int k = 0; k < 8; k++) {
        oxs[k] = alloc_shared(dev, 4u * 4u * 4u);
        oys[k] = alloc_shared(dev, 4u * 4u * 4u);
        id<MTLCommandBuffer> cbi = [q commandBuffer];
        CHECK(bm_gpu_game_zerosum_f32_encode(g_gpu, (__bridge void *)cbi, mk_buf(zs_a, off4),
                                             mk_buf(oxs[k], 0), mk_buf(oys[k], 0), null_buf(), null_buf(), &zp) == BM_OK);
        [cbi commit];
        [cbs addObject:cbi];
    }
    for (int k = 0; k < 8; k++) {
        [cbs[k] waitUntilCompleted];
        CHECK(cbs[k].status == MTLCommandBufferStatusCompleted);
        CHECK(max_abs_diff((float *)((uint8_t *)zs_x.contents + off4), (float *)oxs[k].contents, 16u) < 1.0e-6);
    }

    bm_gpu_game_free(g_gpu);
}

static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    printf("  [hw] extreme HETERO splits, off4 fallback, B=1 fallback & 66-call recalibration (info==NULL)...\n");
    bm_gpu_game *g_het = NULL;
    CHECK(bm_gpu_game_create((__bridge void *)dev, (__bridge void *)q, BM_GAME_HETERO, &g_het, NULL, 0) == BM_OK);

    CHECK(bm_gpu_game_set_split(NULL, 0.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_game_set_split(g_het, NAN) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_game_set_split(g_het, -0.1f) == BM_ERR_RANGE);
    CHECK(bm_gpu_game_set_split(g_het, 1.0f) == BM_ERR_RANGE);

    const uint32_t ng = 64u, m = 16u;
    id<MTLBuffer> ba = alloc_shared(dev, ng * m * m * 4u + 64u);
    id<MTLBuffer> bx = alloc_shared(dev, ng * m * 4u + 64u);
    id<MTLBuffer> by = alloc_shared(dev, ng * m * 4u + 64u);
    uint32_t rng = 0x77119933u;
    for (uint32_t i = 0u; i < ng * m * m; i++) ((float *)ba.contents)[i] = 2.0f * rand_u(&rng) - 1.0f;

    bm_game_zerosum_params zp = bm_game_zerosum_params_default(ng, m, m, 32u);
    float *cx = (float *)malloc(ng * m * 4u);
    float *cy = (float *)malloc(ng * m * 4u);
    CHECK(bm_cpu_game_zerosum_f32((float *)ba.contents, cx, cy, NULL, &zp, NULL) == BM_OK);

    // Extreme splits 0.01 / 0.50 / 0.99
    const float splits[3] = {0.01f, 0.50f, 0.99f};
    for (int si = 0; si < 3; si++) {
        CHECK(bm_gpu_game_set_split(g_het, splits[si]) == BM_OK);
        bm_game_info hi;
        CHECK(bm_gpu_game_zerosum_f32(g_het, mk_buf(ba, 0), mk_buf(bx, 0), mk_buf(by, 0), null_buf(), &zp, &hi) == BM_OK);
        CHECK(hi.gpu_items > 0u && hi.cpu_items > 0u && hi.gpu_items + hi.cpu_items == ng);
        CHECK(max_abs_diff(cx, (float *)bx.contents, ng * m) < 1.0e-5);
    }

    // Unaligned output off=4u cleanly falls back to GPU-only!
    CHECK(bm_gpu_game_set_split(g_het, 0.50f) == BM_OK);
    bm_game_info hi_off;
    CHECK(bm_gpu_game_zerosum_f32(g_het, mk_buf(ba, 0), mk_buf(bx, 4), mk_buf(by, 4), null_buf(), &zp, &hi_off) == BM_OK);
    CHECK(hi_off.gpu_items == ng && hi_off.cpu_items == 0u);
    CHECK(max_abs_diff(cx, (float *)((uint8_t *)bx.contents + 4), ng * m) < 1.0e-5);

    // B = 1 clean fallback
    bm_game_zerosum_params zp1 = bm_game_zerosum_params_default(1u, m, m, 32u);
    bm_game_info hi1;
    CHECK(bm_gpu_game_zerosum_f32(g_het, mk_buf(ba, 0), mk_buf(bx, 0), mk_buf(by, 0), null_buf(), &zp1, &hi1) == BM_OK);
    CHECK(hi1.gpu_items == 1u && hi1.cpu_items == 0u);

    // 66-call steady adaptive recalibration with info == NULL
    CHECK(bm_gpu_game_set_split(g_het, 0.0f) == BM_OK);
    for (int call = 0; call < 66; call++) {
        CHECK(bm_gpu_game_zerosum_f32(g_het, mk_buf(ba, 0), mk_buf(bx, 0), mk_buf(by, 0), null_buf(), &zp, NULL) == BM_OK);
    }
    CHECK(max_abs_diff(cx, (float *)bx.contents, ng * m) < 1.0e-5);

    free(cx); free(cy);
    bm_gpu_game_free(g_het);
}

typedef struct hw_tsan_ctx {
    bm_gpu_game *shared_ctx;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    uint32_t wid;
} hw_tsan_ctx;

static void *hw_tsan_thread(void *arg)
{
    hw_tsan_ctx *c = (hw_tsan_ctx *)arg;
    @autoreleasepool {
        uint32_t rng = 0xCAFE0000u + c->wid * 131u;
        const uint32_t ng = 16u, m = 8u;
        id<MTLBuffer> ba = alloc_shared(c->dev, ng * m * m * 4u);
        id<MTLBuffer> bx = alloc_shared(c->dev, ng * m * 4u);
        id<MTLBuffer> by = alloc_shared(c->dev, ng * m * 4u);
        for (uint32_t i = 0u; i < ng * m * m; i++) ((float *)ba.contents)[i] = 2.0f * rand_u(&rng) - 1.0f;
        bm_game_zerosum_params zp = bm_game_zerosum_params_default(ng, m, m, 24u);
        for (int it = 0; it < 6; it++) {
            if (c->wid == 3u) {
                float ov = (it & 1) ? 0.5f : 0.0f;
                CHECK(bm_gpu_game_set_split(c->shared_ctx, ov) == BM_OK);
            }
            if ((c->wid & 1u) == 0u) {
                CHECK(bm_gpu_game_zerosum_f32(c->shared_ctx, mk_buf(ba, 0), mk_buf(bx, 0), mk_buf(by, 0), null_buf(), &zp, NULL) == BM_OK);
            } else {
                id<MTLCommandBuffer> cb = [c->q commandBuffer];
                CHECK(bm_gpu_game_zerosum_f32_encode(c->shared_ctx, (__bridge void *)cb, mk_buf(ba, 0), mk_buf(bx, 0), mk_buf(by, 0), null_buf(), null_buf(), &zp) == BM_OK);
                [cb commit];
                [cb waitUntilCompleted];
                CHECK(cb.status == MTLCommandBufferStatusCompleted);
            }
        }
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    printf("  [hw] 4-caller shared-handle GPU/HETERO/_encode/set_split TSan stress...\n");
    bm_gpu_game *shared = NULL;
    CHECK(bm_gpu_game_create((__bridge void *)dev, (__bridge void *)q, BM_GAME_HETERO, &shared, NULL, 0) == BM_OK);
    pthread_t th[4];
    hw_tsan_ctx ctxs[4];
    for (uint32_t t = 0u; t < 4u; t++) {
        ctxs[t].shared_ctx = shared;
        ctxs[t].dev = dev;
        ctxs[t].q = q;
        ctxs[t].wid = t;
        pthread_create(&th[t], NULL, hw_tsan_thread, &ctxs[t]);
    }
    for (uint32_t t = 0u; t < 4u; t++) pthread_join(th[t], NULL);
    bm_gpu_game_free(shared);
}

static void test_cpu_audit_hardening(void)
{
    printf("  [cpu] extreme-scale overflow and non-finite hardening checks...\n");
    // 1. DCFR with dcfr_alpha=10, dcfr_beta=10, n_iters=7500 (7500^10 > FLT_MAX).
    kuhn_tree kt;
    build_kuhn_poker(&kt);
    bm_game_cfr_params cp_dcfr =
        bm_game_cfr_params_default(1u, 55u, 54u, 5u, 12u, 24u, 7500u);
    cp_dcfr.algo = BM_GAME_CFR_DCFR;
    cp_dcfr.dcfr_alpha = 10.0f;
    cp_dcfr.dcfr_beta = 10.0f;
    cp_dcfr.dcfr_gamma = 2.0f;
    float strat_dcfr[24], diag_dcfr[4];
    bm_game_info cinfo;
    CHECK(bm_cpu_game_cfr_f32(kt.node_meta, kt.edge_child, kt.edge_prob,
                              kt.level_off, kt.info_meta, kt.payoffs,
                              strat_dcfr, diag_dcfr, &cp_dcfr, &cinfo) == BM_OK);
    for (uint32_t a = 0u; a < 24u; a++) CHECK(isfinite(strat_dcfr[a]) && strat_dcfr[a] >= 0.0f);
    CHECK(isfinite(diag_dcfr[0]) && isfinite(diag_dcfr[3]));

    // 2. CFR+ with SKIP_EXPLOIT and extreme finite payoffs causing regret/value overflow.
    float huge_pay[55];
    for (uint32_t v = 0u; v < 55u; v++) {
        huge_pay[v] = (kt.payoffs[v] > 0.0f) ? 3.0e38f : ((kt.payoffs[v] < 0.0f) ? -3.0e38f : 0.0f);
    }
    bm_game_cfr_params cp_ov =
        bm_game_cfr_params_default(1u, 55u, 54u, 5u, 12u, 24u, 16u);
    cp_ov.flags = BM_GAME_CFR_FLAG_SKIP_EXPLOIT;
    CHECK(bm_cpu_game_cfr_f32(kt.node_meta, kt.edge_child, kt.edge_prob,
                              kt.level_off, kt.info_meta, huge_pay,
                              strat_dcfr, diag_dcfr, &cp_ov, NULL) == BM_ERR_NONFINITE);

    // 3. CE regret evaluation where unnormalized welfare/dev overflows FP32.
    float ce_a[4] = {3.0e38f, 3.0e38f, 3.0e38f, 3.0e38f};
    float ce_b[4] = {3.0e38f, 2.0e38f, 2.0e38f, 3.0e38f};
    float ce_mu[4], ce_dg[4];
    bm_game_ce_params cep = bm_game_ce_params_default(1u, 2u, 2u, 32u);
    CHECK(bm_cpu_game_ce_f32(ce_a, ce_b, ce_mu, ce_dg, &cep, NULL) == BM_ERR_NONFINITE);

    // 4. Shapley EXACT & MC_SYNERGY grand_v FP32 overflow -> BM_ERR_NONFINITE.
    float sh_v[8] = {-3.0e38f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 3.0e38f};
    float sh_phi[8], sh_bz[8], sh_dg[4];
    bm_game_shapley_params shp_ex = bm_game_shapley_params_default(1u, 3u);
    CHECK(bm_cpu_game_shapley_f32(sh_v, NULL, sh_phi, sh_bz, sh_dg, &shp_ex, NULL) == BM_ERR_NONFINITE);

    float sh_w[4] = {1.0e20f, 1.0e20f, 1.0e20f, 1.0e20f};
    bm_game_shapley_params shp_syn = bm_game_shapley_params_default(1u, 4u);
    shp_syn.coop_mode = BM_GAME_SHAPLEY_MC_SYNERGY;
    shp_syn.n_samples = 16u;
    shp_syn.seed = 0x1234ull;
    shp_syn.synergy_scale = 1.0f;
    CHECK(bm_cpu_game_shapley_f32(sh_w, NULL, sh_phi, NULL, sh_dg, &shp_syn, NULL) == BM_ERR_NONFINITE);

    // 5. QRE & Replicator terminal overflow checks.
    float qr_a[8] = {
        3.0e38f,  3.0e38f,
        -3.0e38f, -3.0e38f,
        -3.0e38f, -3.0e38f,
        -3.0e38f, -3.0e38f,
    };
    float qr_b[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float qr_x[4], qr_y[2], qr_dg[4];
    bm_game_qre_params qrp = bm_game_qre_params_default(1u, 4u, 2u, 1u, 0.0f);
    CHECK(bm_cpu_game_qre_f32(qr_a, qr_b, qr_x, qr_y, qr_dg, &qrp, NULL) == BM_ERR_NONFINITE);

    float rp_a[9] = {
        3.0e38f,  3.0e38f,  3.0e38f,
        -3.0e38f, -3.0e38f, -3.0e38f,
        -3.0e38f, -3.0e38f, -3.0e38f,
    };
    float rp_x0[3] = {0.0f, 0.5f, 0.5f}, rp_xo[3], rp_dg[4];
    bm_game_replicator_params rpp =
        bm_game_replicator_params_default(1u, 3u, 1u, 1.0e-3f);
    CHECK(bm_cpu_game_replicator_f32(rp_a, rp_x0, NULL, NULL, NULL, NULL,
                                     rp_xo, NULL, rp_dg, &rpp, NULL) == BM_ERR_NONFINITE);
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    printf("  [hw] extreme-scale overflow and non-finite GPU hardening checks...\n");
    bm_gpu_game *g_gpu = NULL;
    CHECK(bm_gpu_game_create((__bridge void *)dev, (__bridge void *)q, BM_GAME_GPU, &g_gpu, NULL, 0) == BM_OK);

    // 1. DCFR with alpha=10, beta=10, n_iters=7500 on Metal GPU.
    kuhn_tree kt;
    build_kuhn_poker(&kt);
    id<MTLBuffer> b_nm = alloc_shared(dev, 55u * 16u);
    id<MTLBuffer> b_ec = alloc_shared(dev, 54u * 4u);
    id<MTLBuffer> b_ep = alloc_shared(dev, 54u * 4u);
    id<MTLBuffer> b_lo = alloc_shared(dev, 6u * 4u);
    id<MTLBuffer> b_im = alloc_shared(dev, 12u * 16u);
    id<MTLBuffer> b_py = alloc_shared(dev, 55u * 4u);
    id<MTLBuffer> b_st = alloc_shared(dev, 24u * 4u);
    id<MTLBuffer> b_dg = alloc_shared(dev, 16u);
    memcpy(b_nm.contents, kt.node_meta, 55u * 16u);
    memcpy(b_ec.contents, kt.edge_child, 54u * 4u);
    memcpy(b_ep.contents, kt.edge_prob, 54u * 4u);
    memcpy(b_lo.contents, kt.level_off, 6u * 4u);
    memcpy(b_im.contents, kt.info_meta, 12u * 16u);
    memcpy(b_py.contents, kt.payoffs, 55u * 4u);

    bm_game_cfr_params cp_dcfr =
        bm_game_cfr_params_default(1u, 55u, 54u, 5u, 12u, 24u, 7500u);
    cp_dcfr.algo = BM_GAME_CFR_DCFR;
    cp_dcfr.dcfr_alpha = 10.0f;
    cp_dcfr.dcfr_beta = 10.0f;
    cp_dcfr.dcfr_gamma = 2.0f;
    CHECK(bm_gpu_game_cfr_f32(g_gpu, mk_buf(b_nm, 0), mk_buf(b_ec, 0), mk_buf(b_ep, 0),
                              mk_buf(b_lo, 0), mk_buf(b_im, 0), mk_buf(b_py, 0),
                              mk_buf(b_st, 0), mk_buf(b_dg, 0), &cp_dcfr, NULL) == BM_OK);
    for (uint32_t a = 0u; a < 24u; a++) {
        float v = ((float *)b_st.contents)[a];
        CHECK(isfinite(v) && v >= 0.0f);
    }

    // 2. CFR+ SKIP_EXPLOIT extreme overflow on Metal GPU.
    for (uint32_t v = 0u; v < 55u; v++) {
        ((float *)b_py.contents)[v] =
            (kt.payoffs[v] > 0.0f) ? 3.0e38f : ((kt.payoffs[v] < 0.0f) ? -3.0e38f : 0.0f);
    }
    bm_game_cfr_params cp_ov =
        bm_game_cfr_params_default(1u, 55u, 54u, 5u, 12u, 24u, 16u);
    cp_ov.flags = BM_GAME_CFR_FLAG_SKIP_EXPLOIT;
    CHECK(bm_gpu_game_cfr_f32(g_gpu, mk_buf(b_nm, 0), mk_buf(b_ec, 0), mk_buf(b_ep, 0),
                              mk_buf(b_lo, 0), mk_buf(b_im, 0), mk_buf(b_py, 0),
                              mk_buf(b_st, 0), mk_buf(b_dg, 0), &cp_ov, NULL) == BM_ERR_NONFINITE);

    // 3. CE extreme overflow on Metal GPU.
    id<MTLBuffer> b_ca = alloc_shared(dev, 16u);
    id<MTLBuffer> b_cb = alloc_shared(dev, 16u);
    id<MTLBuffer> b_cm = alloc_shared(dev, 16u);
    float ce_a[4] = {3.0e38f, 3.0e38f, 3.0e38f, 3.0e38f};
    float ce_b[4] = {3.0e38f, 2.0e38f, 2.0e38f, 3.0e38f};
    memcpy(b_ca.contents, ce_a, 16u);
    memcpy(b_cb.contents, ce_b, 16u);
    bm_game_ce_params cep = bm_game_ce_params_default(1u, 2u, 2u, 32u);
    CHECK(bm_gpu_game_ce_f32(g_gpu, mk_buf(b_ca, 0), mk_buf(b_cb, 0),
                             mk_buf(b_cm, 0), mk_buf(b_dg, 0), &cep, NULL) == BM_ERR_NONFINITE);

    // 4. Shapley EXACT (both n=3 and n=5) & MC_SYNERGY grand_v FP32 overflow on Metal GPU.
    id<MTLBuffer> b_sv = alloc_shared(dev, 32u * 4u);
    id<MTLBuffer> b_sp = alloc_shared(dev, 32u * 4u);
    id<MTLBuffer> b_sb = alloc_shared(dev, 32u * 4u);
    memset(b_sv.contents, 0, 32u * 4u);
    ((float *)b_sv.contents)[0] = -3.0e38f;
    ((float *)b_sv.contents)[7] = 3.0e38f;
    bm_game_shapley_params shp3 = bm_game_shapley_params_default(1u, 3u);
    CHECK(bm_gpu_game_shapley_f32(g_gpu, mk_buf(b_sv, 0), null_buf(), mk_buf(b_sp, 0),
                                  mk_buf(b_sb, 0), mk_buf(b_dg, 0), &shp3, NULL) == BM_ERR_NONFINITE);

    memset(b_sv.contents, 0, 32u * 4u);
    ((float *)b_sv.contents)[0] = -3.0e38f;
    ((float *)b_sv.contents)[31] = 3.0e38f;
    bm_game_shapley_params shp5 = bm_game_shapley_params_default(1u, 5u);
    CHECK(bm_gpu_game_shapley_f32(g_gpu, mk_buf(b_sv, 0), null_buf(), mk_buf(b_sp, 0),
                                  mk_buf(b_sb, 0), mk_buf(b_dg, 0), &shp5, NULL) == BM_ERR_NONFINITE);

    for (uint32_t i = 0u; i < 4u; i++) ((float *)b_sv.contents)[i] = 1.0e20f;
    bm_game_shapley_params shp_syn = bm_game_shapley_params_default(1u, 4u);
    shp_syn.coop_mode = BM_GAME_SHAPLEY_MC_SYNERGY;
    shp_syn.n_samples = 16u;
    shp_syn.seed = 0x1234ull;
    shp_syn.synergy_scale = 1.0f;
    CHECK(bm_gpu_game_shapley_f32(g_gpu, mk_buf(b_sv, 0), null_buf(), mk_buf(b_sp, 0),
                                  null_buf(), mk_buf(b_dg, 0), &shp_syn, NULL) == BM_ERR_NONFINITE);

    // 5. QRE & Replicator terminal overflow checks on Metal GPU.
    id<MTLBuffer> b_qa = alloc_shared(dev, 36u);
    id<MTLBuffer> b_qb = alloc_shared(dev, 36u);
    id<MTLBuffer> b_qx = alloc_shared(dev, 16u);
    id<MTLBuffer> b_qy = alloc_shared(dev, 16u);
    float qr_a[8] = {
        3.0e38f,  3.0e38f,
        -3.0e38f, -3.0e38f,
        -3.0e38f, -3.0e38f,
        -3.0e38f, -3.0e38f,
    };
    memset(b_qb.contents, 0, 36u);
    memcpy(b_qa.contents, qr_a, 32u);
    bm_game_qre_params qrp = bm_game_qre_params_default(1u, 4u, 2u, 1u, 0.0f);
    CHECK(bm_gpu_game_qre_f32(g_gpu, mk_buf(b_qa, 0), mk_buf(b_qb, 0),
                              mk_buf(b_qx, 0), mk_buf(b_qy, 0), mk_buf(b_dg, 0),
                              &qrp, NULL) == BM_ERR_NONFINITE);

    float rp_a[9] = {
        3.0e38f,  3.0e38f,  3.0e38f,
        -3.0e38f, -3.0e38f, -3.0e38f,
        -3.0e38f, -3.0e38f, -3.0e38f,
    };
    memcpy(b_qa.contents, rp_a, 36u);
    ((float *)b_qx.contents)[0] = 0.0f;
    ((float *)b_qx.contents)[1] = 0.5f;
    ((float *)b_qx.contents)[2] = 0.5f;
    bm_game_replicator_params rpp =
        bm_game_replicator_params_default(1u, 3u, 1u, 1.0e-3f);
    CHECK(bm_gpu_game_replicator_f32(g_gpu, mk_buf(b_qa, 0), mk_buf(b_qx, 0),
                                     null_buf(), null_buf(), null_buf(), null_buf(),
                                     mk_buf(b_qy, 0), null_buf(), mk_buf(b_dg, 0),
                                     &rpp, NULL) == BM_ERR_NONFINITE);

    bm_gpu_game_free(g_gpu);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        int run_hw = (argc >= 2 && strcmp(argv[1], "hw") == 0);
        if (!run_hw) {
            printf("test_game (CPU / non-hw)\n");
            test_cpu_validation();
            test_cpu_analytical_proofs();
            test_cpu_mt_and_tsan();
            test_cpu_audit_hardening();
        } else {
            printf("test_game hw (Metal GPU + HETERO)\n");
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            CHECK(dev != nil);
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil);
            if (dev != nil && q != nil) {
                test_hw_parity_all_tiers(dev, q);
                test_hw_private_and_validation(dev, q);
                test_hw_encode_chain_and_canaries(dev, q);
                test_hw_hetero_splits_and_recal(dev, q);
                test_hw_tsan_stress(dev, q);
                test_hw_audit_hardening(dev, q);
            }
        }
        int f = atomic_load(&g_failures);
        int c = atomic_load(&g_checks);
        printf("test_game%s: %d checks, %d failures\n", run_hw ? " hw" : "", c, f);
        return f == 0 ? 0 : 1;
    }
}
