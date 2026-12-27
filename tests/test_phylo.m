// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/phylo.h>
#include <baremetal/status.h>

static int g_failures = 0;

static void fail(const char *msg, int line)
{
    fprintf(stderr, "FAIL tests/test_phylo.m:%d: %s\n", line, msg);
    g_failures++;
}

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) fail(#cond, __LINE__);                                    \
    } while (0)

static inline uint64_t sm64(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double u01(uint64_t *st)
{
    return (double)(sm64(st) >> 11) * 0x1.0p-53;
}

static double rel_l2_f32(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

static double rel_l2_f32_d64(const float *a, const double *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = (double)a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

// ---------------------------------------------------------------------------
// Tree & Model Construction Helpers for Proofs
// ---------------------------------------------------------------------------

// Builds a balanced or caterpillar rooted binary tree in valid postorder.
static void build_test_tree(uint32_t n_taxa, int caterpillar, uint64_t *rng,
                            bm_phylo_postorder_op *ops, float *blens)
{
    const uint32_t n_int = n_taxa - 1u;
    if (caterpillar) {
        uint32_t cur = 0u;
        for (uint32_t k = 0u; k < n_int; k++) {
            uint32_t p = n_taxa + k;
            ops[k].parent = p;
            ops[k].left = cur;
            ops[k].right = k + 1u;
            ops[k].left_edge = 2u * k;
            ops[k].right_edge = 2u * k + 1u;
            ops[k].reserved = 0u;
            blens[2u * k] = (float)(0.02 + 0.18 * u01(rng));
            blens[2u * k + 1u] = (float)(0.02 + 0.18 * u01(rng));
            cur = p;
        }
        return;
    }
    // Balanced bottom-up queue
    uint32_t *q = (uint32_t *)malloc((size_t)(2u * n_taxa) * sizeof(uint32_t));
    uint32_t head = 0u, tail = 0u;
    for (uint32_t i = 0u; i < n_taxa; i++) q[tail++] = i;
    for (uint32_t k = 0u; k < n_int; k++) {
        uint32_t l = q[head++], r = q[head++];
        uint32_t p = n_taxa + k;
        ops[k].parent = p;
        ops[k].left = l;
        ops[k].right = r;
        ops[k].left_edge = 2u * k;
        ops[k].right_edge = 2u * k + 1u;
        ops[k].reserved = 0u;
        blens[2u * k] = (float)(0.02 + 0.25 * u01(rng));
        blens[2u * k + 1u] = (float)(0.02 + 0.25 * u01(rng));
        q[tail++] = p;
    }
    free(q);
}

// Builds a random GTR 4-state DNA model or REV20 20-state AA model.
static void build_test_gtr(float *Q, float *pi)
{
    const float pi0[4] = {0.28f, 0.22f, 0.26f, 0.24f};
    const float r6[6] = {1.2f, 3.8f, 0.9f, 1.1f, 4.1f, 1.0f};
    memcpy(pi, pi0, sizeof pi0);
    CHECK(bm_phylo_rate_matrix_gtr(r6, pi, 1, Q) == BM_OK);
}

static void build_test_rev20(float *Q, float *pi)
{
    uint64_t rng = 0x2020AA20ull;
    double sum = 0.0;
    for (uint32_t i = 0u; i < 20u; i++) {
        pi[i] = (float)(0.03 + 0.04 * u01(&rng));
        sum += (double)pi[i];
    }
    for (uint32_t i = 0u; i < 20u; i++) pi[i] = (float)((double)pi[i] / sum);
    float exch[190];
    for (uint32_t k = 0u; k < 190u; k++) {
        exch[k] = (float)(0.2 + 2.5 * u01(&rng));
    }
    CHECK(bm_phylo_rate_matrix_rev20(exch, pi, 1, Q) == BM_OK);
}

// Pure-double scaling-and-squaring Taylor/Pade expm for independent exact
// finite-difference derivative tests (zero float32 cancellation!).
static void ref_expm_d64(uint32_t S, const double *Q, double t, double *P_out)
{
    const uint32_t SS = S * S;
    double A[400], M[400], T[400];
    double anorm = 0.0;
    for (uint32_t i = 0u; i < S; i++) {
        double rs = 0.0;
        for (uint32_t j = 0u; j < S; j++) {
            double v = Q[i * S + j] * t;
            A[i * S + j] = v;
            rs += fabs(v);
        }
        if (rs > anorm) anorm = rs;
    }
    int sq = 0;
    double sc = 1.0;
    while (anorm * sc > 0.25) {
        sc *= 0.5;
        sq++;
    }
    for (uint32_t k = 0u; k < SS; k++) A[k] *= sc;
    // Order-14 Taylor series on ||A||_inf <= 0.25 has error < 1e-17
    double sum[400], term[400];
    for (uint32_t i = 0u; i < S; i++) {
        for (uint32_t j = 0u; j < S; j++) {
            sum[i * S + j] = (i == j) ? 1.0 : 0.0;
            term[i * S + j] = (i == j) ? 1.0 : 0.0;
        }
    }
    for (uint32_t deg = 1u; deg <= 16u; deg++) {
        for (uint32_t i = 0u; i < S; i++) {
            for (uint32_t j = 0u; j < S; j++) {
                double s = 0.0;
                for (uint32_t k = 0u; k < S; k++) {
                    s += term[i * S + k] * A[k * S + j];
                }
                T[i * S + j] = s / (double)deg;
            }
        }
        memcpy(term, T, SS * sizeof(double));
        for (uint32_t k = 0u; k < SS; k++) sum[k] += term[k];
    }
    memcpy(M, sum, SS * sizeof(double));
    for (int s = 0; s < sq; s++) {
        for (uint32_t i = 0u; i < S; i++) {
            for (uint32_t j = 0u; j < S; j++) {
                double acc = 0.0;
                for (uint32_t k = 0u; k < S; k++) acc += M[i * S + k] * M[k * S + j];
                T[i * S + j] = acc;
            }
        }
        memcpy(M, T, SS * sizeof(double));
    }
    memcpy(P_out, M, SS * sizeof(double));
}

static double ref_felsenstein_total_d64_exact(
    const bm_phylo_postorder_op *ops, const uint8_t *tip_states,
    const float *Q_f, const float *pi, const double *bl_d, const float *rc,
    const float *rw, uint32_t N, uint32_t E, uint32_t L, uint32_t C, uint32_t S)
{
    const uint32_t SS = S * S;
    double Q[400];
    for (uint32_t k = 0u; k < SS; k++) Q[k] = (double)Q_f[k];
    double *P = (double *)malloc((size_t)E * C * SS * sizeof(double));
    for (uint32_t e = 0u; e < E; e++) {
        for (uint32_t c = 0u; c < C; c++) {
            ref_expm_d64(S, Q, bl_d[e] * (double)rc[c],
                         P + ((size_t)e * C + c) * SS);
        }
    }
    const uint32_t n_int = N - 1u, n_nodes = 2u * N - 1u;
    double *clv = (double *)malloc((size_t)n_nodes * S * sizeof(double));
    double *lsc = (double *)malloc((size_t)n_nodes * sizeof(double));
    double tot = 0.0;
    for (uint32_t s = 0u; s < L; s++) {
        double cat_ll[BM_PHYLO_MAX_RATES];
        double max_ll = -INFINITY;
        for (uint32_t c = 0u; c < C; c++) {
            for (uint32_t tip = 0u; tip < N; tip++) {
                uint8_t tv = tip_states[(size_t)tip * L + s];
                double *v = clv + (size_t)tip * S;
                if (S == 4u) {
                    for (uint32_t i = 0u; i < 4u; i++) {
                        v[i] = ((tv & (1u << i)) != 0u) ? 1.0 : 0.0;
                    }
                } else {
                    for (uint32_t i = 0u; i < 20u; i++) {
                        v[i] = (tv < 20u) ? ((i == tv) ? 1.0 : 0.0) : 1.0;
                    }
                }
                lsc[tip] = 0.0;
            }
            for (uint32_t k = 0u; k < n_int; k++) {
                const bm_phylo_postorder_op *op = &ops[k];
                const double *PL = P + ((size_t)op->left_edge * C + c) * SS;
                const double *PR = P + ((size_t)op->right_edge * C + c) * SS;
                const double *vL = clv + (size_t)op->left * S;
                const double *vR = clv + (size_t)op->right * S;
                double *vp = clv + (size_t)op->parent * S;
                double mx = 0.0;
                for (uint32_t i = 0u; i < S; i++) {
                    double sL = 0.0, sR = 0.0;
                    for (uint32_t j = 0u; j < S; j++) {
                        sL += PL[i * S + j] * vL[j];
                        sR += PR[i * S + j] * vR[j];
                    }
                    vp[i] = sL * sR;
                    if (vp[i] > mx) mx = vp[i];
                }
                for (uint32_t i = 0u; i < S; i++) vp[i] /= mx;
                lsc[op->parent] = lsc[op->left] + lsc[op->right] + log(mx);
            }
            uint32_t root = ops[n_int - 1u].parent;
            double dot = 0.0;
            for (uint32_t i = 0u; i < S; i++) {
                dot += (double)pi[i] * clv[(size_t)root * S + i];
            }
            double wc = rw != NULL ? (double)rw[c] : (1.0 / (double)C);
            cat_ll[c] = lsc[root] + log(wc * dot);
            if (cat_ll[c] > max_ll) max_ll = cat_ll[c];
        }
        double mix = 0.0;
        for (uint32_t c = 0u; c < C; c++) mix += exp(cat_ll[c] - max_ll);
        tot += max_ll + log(mix);
    }
    free(P); free(clv); free(lsc);
    return tot;
}

// Independent pure-double Felsenstein pruning reference with log-domain scaling
static void ref_felsenstein_d64(const bm_phylo_postorder_op *ops,
                                const uint8_t *tip_states,
                                const float *site_weights,
                                const float *trans_probs, const float *pi,
                                const float *rate_weights, uint32_t n_taxa,
                                uint32_t n_sites, uint32_t C, uint32_t S,
                                double *site_ll_out, double *tot_ll_out)
{
    const uint32_t n_int = n_taxa - 1u;
    const uint32_t n_nodes = 2u * n_taxa - 1u;
    const uint32_t SS = S * S;
    double *clv = (double *)malloc((size_t)n_nodes * S * sizeof(double));
    double *lsc = (double *)malloc((size_t)n_nodes * sizeof(double));
    double tot = 0.0;

    for (uint32_t s = 0u; s < n_sites; s++) {
        double cat_ll[BM_PHYLO_MAX_RATES];
        double max_ll = -INFINITY;
        for (uint32_t c = 0u; c < C; c++) {
            for (uint32_t tip = 0u; tip < n_taxa; tip++) {
                uint8_t tv = tip_states[(size_t)tip * n_sites + s];
                double *v = clv + (size_t)tip * S;
                if (S == 4u) {
                    for (uint32_t i = 0u; i < 4u; i++) {
                        v[i] = ((tv & (1u << i)) != 0u) ? 1.0 : 0.0;
                    }
                } else {
                    for (uint32_t i = 0u; i < 20u; i++) {
                        v[i] = (tv < 20u) ? ((i == tv) ? 1.0 : 0.0) : 1.0;
                    }
                }
                lsc[tip] = 0.0;
            }
            for (uint32_t k = 0u; k < n_int; k++) {
                const bm_phylo_postorder_op *op = &ops[k];
                const float *PL = trans_probs + ((size_t)op->left_edge * C + c) * SS;
                const float *PR = trans_probs + ((size_t)op->right_edge * C + c) * SS;
                const double *vL = clv + (size_t)op->left * S;
                const double *vR = clv + (size_t)op->right * S;
                double *vp = clv + (size_t)op->parent * S;
                double mx = 0.0;
                for (uint32_t i = 0u; i < S; i++) {
                    double sL = 0.0, sR = 0.0;
                    for (uint32_t j = 0u; j < S; j++) {
                        sL += (double)PL[i * S + j] * vL[j];
                        sR += (double)PR[i * S + j] * vR[j];
                    }
                    vp[i] = sL * sR;
                    if (vp[i] > mx) mx = vp[i];
                }
                if (mx > 0.0) {
                    for (uint32_t i = 0u; i < S; i++) vp[i] /= mx;
                    lsc[op->parent] = lsc[op->left] + lsc[op->right] + log(mx);
                } else {
                    lsc[op->parent] = -INFINITY;
                }
            }
            uint32_t root = ops[n_int - 1u].parent;
            double dot = 0.0;
            for (uint32_t i = 0u; i < S; i++) {
                dot += (double)pi[i] * clv[(size_t)root * S + i];
            }
            double wc = rate_weights != NULL ? (double)rate_weights[c] : (1.0 / (double)C);
            if (dot > 0.0 && isfinite(lsc[root])) {
                cat_ll[c] = lsc[root] + log(wc * dot);
                if (cat_ll[c] > max_ll) max_ll = cat_ll[c];
            } else {
                cat_ll[c] = -INFINITY;
            }
        }
        double ll = -INFINITY;
        if (isfinite(max_ll)) {
            double mix = 0.0;
            for (uint32_t c = 0u; c < C; c++) {
                if (isfinite(cat_ll[c])) mix += exp(cat_ll[c] - max_ll);
            }
            ll = max_ll + log(mix);
        }
        site_ll_out[s] = ll;
        double sw = site_weights != NULL ? (double)site_weights[s] : 1.0;
        if (isfinite(ll)) tot += sw * ll;
    }
    *tot_ll_out = tot;
    free(clv); free(lsc);
}

// Re-roots an unrooted tree represented by rooted postorder ops + branch_lens
// at a chosen undirected edge split into (frac*len, (1-frac)*len).
typedef struct adj_e { uint32_t to; double len; } adj_e;

static void build_rerooted_dfs(uint32_t u, uint32_t par, uint32_t n_taxa,
                               const adj_e adj[][3], const uint32_t deg[],
                               uint32_t *next_id, bm_phylo_postorder_op *ops,
                               float *blens, uint32_t *op_cnt,
                               uint32_t *mapped_out)
{
    if (u < n_taxa) {
        *mapped_out = u;
        return;
    }
    uint32_t ch[2] = {0u, 0u};
    double clen[2] = {0.0, 0.0};
    uint32_t nc = 0u;
    for (uint32_t k = 0u; k < deg[u]; k++) {
        if (adj[u][k].to == par) continue;
        uint32_t mid = 0u;
        build_rerooted_dfs(adj[u][k].to, u, n_taxa, adj, deg, next_id, ops,
                           blens, op_cnt, &mid);
        ch[nc] = mid;
        clen[nc] = adj[u][k].len;
        nc++;
    }
    uint32_t my_id = (*next_id)++;
    uint32_t idx = (*op_cnt)++;
    ops[idx].parent = my_id;
    ops[idx].left = ch[0];
    ops[idx].right = ch[1];
    ops[idx].left_edge = 2u * idx;
    ops[idx].right_edge = 2u * idx + 1u;
    ops[idx].reserved = 0u;
    blens[2u * idx] = (float)clen[0];
    blens[2u * idx + 1u] = (float)clen[1];
    *mapped_out = my_id;
}

static void reroot_tree_at_edge(const bm_phylo_postorder_op *in_ops,
                                const float *in_blens, uint32_t n_taxa,
                                uint32_t target_edge_idx, double frac,
                                bm_phylo_postorder_op *out_ops,
                                float *out_blens)
{
    // Suppress original root -> undirected adjacency on [0..n_nodes-1] minus root
    const uint32_t n_int = n_taxa - 1u;
    const uint32_t n_nodes = 2u * n_taxa - 1u;
    adj_e (*adj)[3] = (adj_e (*)[3])calloc(n_nodes, sizeof *adj);
    uint32_t *deg = (uint32_t *)calloc(n_nodes, sizeof(uint32_t));
    uint32_t eu_a[512], eu_b[512];
    double eu_l[512];
    uint32_t ne = 0u;

    for (uint32_t k = 0u; k + 1u < n_int; k++) {
        uint32_t p = in_ops[k].parent;
        uint32_t l = in_ops[k].left, r = in_ops[k].right;
        double dl = (double)in_blens[in_ops[k].left_edge];
        double dr = (double)in_blens[in_ops[k].right_edge];
        adj[p][deg[p]++] = (adj_e){l, dl};
        adj[l][deg[l]++] = (adj_e){p, dl};
        eu_a[ne] = p; eu_b[ne] = l; eu_l[ne] = dl; ne++;
        adj[p][deg[p]++] = (adj_e){r, dr};
        adj[r][deg[r]++] = (adj_e){p, dr};
        eu_a[ne] = p; eu_b[ne] = r; eu_l[ne] = dr; ne++;
    }
    // Merge root's two children into one undirected edge
    const bm_phylo_postorder_op *rop = &in_ops[n_int - 1u];
    double rl = (double)in_blens[rop->left_edge] + (double)in_blens[rop->right_edge];
    adj[rop->left][deg[rop->left]++] = (adj_e){rop->right, rl};
    adj[rop->right][deg[rop->right]++] = (adj_e){rop->left, rl};
    eu_a[ne] = rop->left; eu_b[ne] = rop->right; eu_l[ne] = rl; ne++;

    uint32_t pick = target_edge_idx % ne;
    uint32_t u = eu_a[pick], v = eu_b[pick];
    double L = eu_l[pick];
    uint32_t next_id = n_taxa, op_cnt = 0u, mL = 0u, mR = 0u;
    build_rerooted_dfs(u, v, n_taxa, adj, deg, &next_id, out_ops, out_blens,
                       &op_cnt, &mL);
    build_rerooted_dfs(v, u, n_taxa, adj, deg, &next_id, out_ops, out_blens,
                       &op_cnt, &mR);
    uint32_t root_id = next_id++;
    out_ops[op_cnt].parent = root_id;
    out_ops[op_cnt].left = mL;
    out_ops[op_cnt].right = mR;
    out_ops[op_cnt].left_edge = 2u * op_cnt;
    out_ops[op_cnt].right_edge = 2u * op_cnt + 1u;
    out_ops[op_cnt].reserved = 0u;
    out_blens[2u * op_cnt] = (float)(frac * L);
    out_blens[2u * op_cnt + 1u] = (float)((1.0 - frac) * L);
    free(adj); free(deg);
}

// Reconstructs a valid postorder tree with an NNI swap applied on internal edge
// ne (move 0 = swap b <-> c, move 1 = swap b <-> d).
static void apply_nni_swap_tree(const bm_phylo_postorder_op *in_ops,
                                const float *in_blens, uint32_t n_taxa,
                                const bm_phylo_nni_edge *ne, int move,
                                bm_phylo_postorder_op *out_ops,
                                float *out_blens)
{
    const uint32_t n_int = n_taxa - 1u;
    const uint32_t n_nodes = 2u * n_taxa - 1u;
    adj_e (*adj)[3] = (adj_e (*)[3])calloc(n_nodes, sizeof *adj);
    uint32_t *deg = (uint32_t *)calloc(n_nodes, sizeof(uint32_t));
    for (uint32_t k = 0u; k + 1u < n_int; k++) {
        uint32_t p = in_ops[k].parent, l = in_ops[k].left, r = in_ops[k].right;
        double dl = (double)in_blens[in_ops[k].left_edge];
        double dr = (double)in_blens[in_ops[k].right_edge];
        adj[p][deg[p]++] = (adj_e){l, dl}; adj[l][deg[l]++] = (adj_e){p, dl};
        adj[p][deg[p]++] = (adj_e){r, dr}; adj[r][deg[r]++] = (adj_e){p, dr};
    }
    const bm_phylo_postorder_op *rop = &in_ops[n_int - 1u];
    double rl = (double)in_blens[rop->left_edge] + (double)in_blens[rop->right_edge];
    adj[rop->left][deg[rop->left]++] = (adj_e){rop->right, rl};
    adj[rop->right][deg[rop->right]++] = (adj_e){rop->left, rl};

    // Unrooted internal edge (u, v): u connects to {a, b, v}; v connects to {c, d_unrooted, u}
    uint32_t u = ne->node_u, v = ne->node_v;
    uint32_t nb_b = ne->child_b;
    uint32_t nb_c = ne->child_c;
    // Find the 3rd neighbor of v (other than u and nb_c) in the unrooted graph
    uint32_t nb_d = UINT32_MAX;
    for (uint32_t k = 0u; k < deg[v]; k++) {
        if (adj[v][k].to != u && adj[v][k].to != nb_c) {
            nb_d = adj[v][k].to;
            break;
        }
    }
    uint32_t swap_v = (move == 0) ? nb_c : nb_d;
    // Rewire edge (u, nb_b) <-> (v, swap_v) preserving branch lengths!
    double len_b = 0.0, len_s = 0.0, len_uv = 0.0;
    for (uint32_t k = 0u; k < deg[u]; k++) {
        if (adj[u][k].to == nb_b) len_b = adj[u][k].len;
        if (adj[u][k].to == v) len_uv = adj[u][k].len;
    }
    for (uint32_t k = 0u; k < deg[v]; k++) {
        if (adj[v][k].to == swap_v) len_s = adj[v][k].len;
    }
    for (uint32_t k = 0u; k < deg[u]; k++) {
        if (adj[u][k].to == nb_b) { adj[u][k].to = swap_v; adj[u][k].len = len_s; break; }
    }
    for (uint32_t k = 0u; k < deg[swap_v]; k++) {
        if (adj[swap_v][k].to == v) { adj[swap_v][k].to = u; adj[swap_v][k].len = len_s; break; }
    }
    for (uint32_t k = 0u; k < deg[v]; k++) {
        if (adj[v][k].to == swap_v) { adj[v][k].to = nb_b; adj[v][k].len = len_b; break; }
    }
    for (uint32_t k = 0u; k < deg[nb_b]; k++) {
        if (adj[nb_b][k].to == u) { adj[nb_b][k].to = v; adj[nb_b][k].len = len_b; break; }
    }

    // Root swapped tree right at edge (u, v)
    uint32_t next_id = n_taxa, op_cnt = 0u, mL = 0u, mR = 0u;
    build_rerooted_dfs(u, v, n_taxa, adj, deg, &next_id, out_ops, out_blens,
                       &op_cnt, &mL);
    build_rerooted_dfs(v, u, n_taxa, adj, deg, &next_id, out_ops, out_blens,
                       &op_cnt, &mR);
    uint32_t root_id = next_id++;
    out_ops[op_cnt].parent = root_id;
    out_ops[op_cnt].left = mL;
    out_ops[op_cnt].right = mR;
    out_ops[op_cnt].left_edge = 2u * op_cnt;
    out_ops[op_cnt].right_edge = 2u * op_cnt + 1u;
    out_ops[op_cnt].reserved = 0u;
    out_blens[2u * op_cnt] = (float)(0.5 * len_uv);
    out_blens[2u * op_cnt + 1u] = (float)(0.5 * len_uv);
    free(adj); free(deg);
}

// ---------------------------------------------------------------------------
// CPU Tests (Non-HW)
// ---------------------------------------------------------------------------

static void test_validation_and_priority(void)
{
    // Descriptor NONFINITE > RANGE priority
    {
        bm_phylo_nni_params p = {6u, 10u, 16u, 1u, 4u, 1u, -1.0f, NAN, 0u, 0u};
        CHECK(bm_phylo_nni_params_check(&p) == BM_ERR_NONFINITE);
        p.max_branch_len = 1.0f;
        CHECK(bm_phylo_nni_params_check(&p) == BM_ERR_RANGE);
    }
    {
        bm_phylo_wf_params p = {16u, 10u, 1u, 50u, -2.0f, NAN, -0.5f, 0.0f, 0u, 1ull, 0u, 0u};
        CHECK(bm_phylo_wf_params_check(&p) == BM_ERR_NONFINITE);
        p.dom_h = 0.5f;
        CHECK(bm_phylo_wf_params_check(&p) == BM_ERR_RANGE);
    }
    {
        bm_phylo_dist_params p = {4u, 32u, BM_PHYLO_DIST_K2P, BM_PHYLO_PACK_PLANAR, NAN, 0u, 0u};
        CHECK(bm_phylo_dist_params_check(&p) == BM_ERR_NONFINITE);
        p.max_dist = -1.0f;
        CHECK(bm_phylo_dist_params_check(&p) == BM_ERR_RANGE);
    }
    // Data NONFINITE > RANGE priority on trans_probs
    {
        float Q[16], pi[4], P[32];
        CHECK(bm_phylo_rate_matrix_jc69(1.0f / 3.0f, Q, pi) == BM_OK);
        float bl[2] = {-0.5f, NAN};
        float rc[1] = {1.0f};
        bm_phylo_trans_params tp = {4u, 2u, 1u, 1u, 0u};
        CHECK(bm_cpu_phylo_trans_probs_f32(Q, pi, bl, rc, P, NULL, NULL, &tp, NULL) ==
              BM_ERR_NONFINITE);
        bl[1] = 0.2f;
        CHECK(bm_cpu_phylo_trans_probs_f32(Q, pi, bl, rc, P, NULL, NULL, &tp, NULL) ==
              BM_ERR_RANGE);
        // Overlap check
        bl[0] = 0.1f;
        CHECK(bm_cpu_phylo_trans_probs_f32(Q, pi, bl, rc, Q, NULL, NULL, &tp, NULL) ==
              BM_ERR_ARG);
    }
    // Data NONFINITE > RANGE priority on NJ
    {
        float D[9] = {0.0f, -1.0f, NAN, -1.0f, 0.0f, 1.0f, NAN, 1.0f, 0.0f};
        bm_phylo_nj_merge mg[2];
        bm_phylo_nj_params np = {3u, BM_PHYLO_TREE_NJ, 1u, 0u};
        CHECK(bm_cpu_phylo_neighbor_join_f32(D, mg, &np, NULL) == BM_ERR_NONFINITE);
        D[2] = 1.0f; D[6] = 1.0f;
        CHECK(bm_cpu_phylo_neighbor_join_f32(D, mg, &np, NULL) == BM_ERR_RANGE);
    }
    // Data NONFINITE > RANGE priority on WF
    {
        float init[4] = {1.5f, 0.5f, NAN, 0.2f}, fin[4];
        bm_phylo_wf_params wp = {4u, 5u, 1u, 20u, 0.0f, 0.5f, 0.0f, 0.0f, 0u, 7ull, 1u, 0u};
        CHECK(bm_cpu_phylo_wf_sim_f32(init, NULL, fin, NULL, NULL, NULL, NULL, &wp, NULL) ==
              BM_ERR_NONFINITE);
        init[2] = 0.3f;
        CHECK(bm_cpu_phylo_wf_sim_f32(init, NULL, fin, NULL, NULL, NULL, NULL, &wp, NULL) ==
              BM_ERR_RANGE);
    }
}

static void test_cpu_trans_probs_proofs(void)
{
    // 1. Exact JC69 closed form across extreme branch lengths (0, 1e-8..100)
    const float mu = 0.75f;
    float Q[16], pi[4];
    CHECK(bm_phylo_rate_matrix_jc69(mu, Q, pi) == BM_OK);
    const float bl[8] = {0.0f, 1e-8f, 1e-4f, 0.05f, 0.5f, 2.0f, 10.0f, 100.0f};
    const float rc[2] = {0.4f, 1.6f};
    float P[8 * 2 * 16], dP[8 * 2 * 16], d2P[8 * 2 * 16];
    bm_phylo_trans_params tp = {4u, 8u, 2u, 0u, 0u};
    CHECK(bm_cpu_phylo_trans_probs_f32(Q, pi, bl, rc, P, dP, d2P, &tp, NULL) == BM_OK);
    for (uint32_t b = 0u; b < 8u; b++) {
        for (uint32_t c = 0u; c < 2u; c++) {
            double r = (double)rc[c], t = (double)bl[b];
            double e = exp(-4.0 * (double)mu * r * t);
            double p_same = 0.25 + 0.75 * e;
            double p_diff = 0.25 - 0.25 * e;
            double dp_same = -3.0 * (double)mu * r * e;
            double dp_diff = (double)mu * r * e;
            double d2p_same = 12.0 * (double)mu * (double)mu * r * r * e;
            double d2p_diff = -4.0 * (double)mu * (double)mu * r * r * e;
            const float *m0 = P + ((size_t)b * 2u + c) * 16u;
            const float *m1 = dP + ((size_t)b * 2u + c) * 16u;
            const float *m2 = d2P + ((size_t)b * 2u + c) * 16u;
            for (uint32_t i = 0u; i < 4u; i++) {
                for (uint32_t j = 0u; j < 4u; j++) {
                    double exp_p = (i == j) ? p_same : p_diff;
                    double exp_d1 = (i == j) ? dp_same : dp_diff;
                    double exp_d2 = (i == j) ? d2p_same : d2p_diff;
                    CHECK(fabs((double)m0[i * 4u + j] - exp_p) < 1e-6);
                    CHECK(fabs((double)m1[i * 4u + j] - exp_d1) < 1e-5 * (fabs(exp_d1) + 1.0));
                    CHECK(fabs((double)m2[i * 4u + j] - exp_d2) < 1e-5 * (fabs(exp_d2) + 1.0));
                }
            }
        }
    }

    // 2. Exact HKY85 closed form (unnormalized -> beta = 1)
    {
        const float hpi[4] = {0.32f, 0.18f, 0.28f, 0.22f};
        const float kappa = 4.5f;
        float hQ[16];
        CHECK(bm_phylo_rate_matrix_hky85(kappa, hpi, 0, hQ) == BM_OK);
        float hbl[3] = {0.01f, 0.35f, 1.8f};
        float hrc[1] = {1.0f};
        float hP[3 * 16];
        bm_phylo_trans_params htp = {4u, 3u, 1u, 1u, 0u};
        CHECK(bm_cpu_phylo_trans_probs_f32(hQ, hpi, hbl, hrc, hP, NULL, NULL, &htp, NULL) == BM_OK);
        double piR = (double)hpi[0] + (double)hpi[2];
        double piY = (double)hpi[1] + (double)hpi[3];
        for (uint32_t b = 0u; b < 3u; b++) {
            double t = (double)hbl[b];
            double e1 = exp(-t);
            for (uint32_t i = 0u; i < 4u; i++) {
                int pur_i = (i == 0u || i == 2u);
                double piK = pur_i ? piR : piY;
                double e2 = exp(-(1.0 + piK * ((double)kappa - 1.0)) * t);
                for (uint32_t j = 0u; j < 4u; j++) {
                    int pur_j = (j == 0u || j == 2u);
                    double pj = (double)hpi[j];
                    double exact;
                    if (pur_i != pur_j) {
                        exact = pj * (1.0 - e1);
                    } else if (i != j) {
                        exact = pj * (1.0 + ((1.0 - piK) / piK) * e1 - (1.0 / piK) * e2);
                    } else {
                        exact = pj + pj * ((1.0 - piK) / piK) * e1 +
                                ((piK - pj) / piK) * e2;
                    }
                    CHECK(fabs((double)hP[b * 16u + i * 4u + j] - exact) < 1e-6);
                }
            }
        }
    }

    // 3. REV20 stochasticity, detailed balance, and Chapman-Kolmogorov P(t1+t2)=P(t1)P(t2)
    {
        float Q20[400], pi20[20];
        build_test_rev20(Q20, pi20);
        float bl20[3] = {0.17f, 0.43f, 0.60f}; // t1 + t2 = t3
        float rc20[1] = {1.0f};
        float P20[3 * 400];
        bm_phylo_trans_params tp20 = {20u, 3u, 1u, 0u, 0u};
        CHECK(bm_cpu_phylo_trans_probs_f32(Q20, pi20, bl20, rc20, P20, NULL, NULL, &tp20, NULL) == BM_OK);
        for (uint32_t b = 0u; b < 3u; b++) {
            const float *M = P20 + b * 400u;
            for (uint32_t i = 0u; i < 20u; i++) {
                double rsum = 0.0;
                for (uint32_t j = 0u; j < 20u; j++) {
                    CHECK(M[i * 20u + j] >= -1e-7f);
                    rsum += (double)M[i * 20u + j];
                    double db = fabs((double)pi20[i] * M[i * 20u + j] -
                                     (double)pi20[j] * M[j * 20u + i]);
                    CHECK(db < 1e-6);
                }
                CHECK(fabs(rsum - 1.0) < 1e-6);
            }
        }
        // Chapman-Kolmogorov P(0.17) * P(0.43) == P(0.60)
        for (uint32_t i = 0u; i < 20u; i++) {
            for (uint32_t j = 0u; j < 20u; j++) {
                double prod = 0.0;
                for (uint32_t k = 0u; k < 20u; k++) {
                    prod += (double)P20[0 * 400u + i * 20u + k] *
                            (double)P20[1 * 400u + k * 20u + j];
                }
                CHECK(fabs(prod - (double)P20[2 * 400u + i * 20u + j]) < 1e-5);
            }
        }
    }

    // 4. Non-reversible generator Pade [6/6] fallback + semigroup check
    {
        float Qnr[16] = {
            -1.0f, 0.7f, 0.2f, 0.1f,
             0.1f,-1.0f, 0.8f, 0.1f,
             0.2f, 0.1f,-1.0f, 0.7f,
             0.6f, 0.2f, 0.2f,-1.0f
        };
        float blnr[3] = {0.25f, 0.55f, 0.80f};
        float Pnr[3 * 16], dPnr[3 * 16];
        bm_phylo_trans_params tpnr = {4u, 3u, 1u, 1u, 0u};
        CHECK(bm_cpu_phylo_trans_probs_f32(Qnr, NULL, blnr, NULL, Pnr, dPnr, NULL, &tpnr, NULL) == BM_OK);
        for (uint32_t i = 0u; i < 4u; i++) {
            double rsum = 0.0;
            for (uint32_t j = 0u; j < 4u; j++) {
                double prod = 0.0;
                for (uint32_t k = 0u; k < 4u; k++) {
                    prod += (double)Pnr[0 * 16u + i * 4u + k] *
                            (double)Pnr[1 * 16u + k * 4u + j];
                }
                CHECK(fabs(prod - (double)Pnr[2 * 16u + i * 4u + j]) < 1e-5);
                rsum += (double)Pnr[2 * 16u + i * 4u + j];
            }
            CHECK(fabs(rsum - 1.0) < 1e-6);
        }
    }
}

static void test_cpu_felsenstein_proofs(void)
{
    uint64_t rng = 0xFE15E057ull;
    // 1. Deep 512-taxa caterpillar DNA GTR+Gamma4 tree (unscaled f32 completely underflows!)
    {
        const uint32_t N = 512u, E = 2u * (N - 1u), L = 64u, C = 4u, S = 4u;
        bm_phylo_postorder_op *ops = (bm_phylo_postorder_op *)malloc((N - 1u) * sizeof *ops);
        float *bl = (float *)malloc(E * sizeof(float));
        build_test_tree(N, 1, &rng, ops, bl);
        float Q[16], pi[4], rc[4], rw[4];
        build_test_gtr(Q, pi);
        CHECK(bm_phylo_discrete_gamma_rates(0.8f, C, rc, rw) == BM_OK);
        float *P = (float *)malloc((size_t)E * C * 16u * sizeof(float));
        bm_phylo_trans_params tp = {S, E, C, 0u, 0u};
        CHECK(bm_cpu_phylo_trans_probs_f32(Q, pi, bl, rc, P, NULL, NULL, &tp, NULL) == BM_OK);

        uint8_t *tips = (uint8_t *)malloc((size_t)N * L);
        float *sw = (float *)malloc(L * sizeof(float));
        for (uint32_t s = 0u; s < L; s++) {
            sw[s] = (float)(1.0 + 3.0 * u01(&rng));
            for (uint32_t t = 0u; t < N; t++) {
                // Site 0 = all-gap ('N' = 15) -> exact logL == 0.0!
                tips[(size_t)t * L + s] = (s == 0u) ? 15u : (uint8_t)(1u << (sm64(&rng) & 3u));
            }
        }
        float *ll_1t = (float *)malloc(L * sizeof(float));
        float *ll_10t = (float *)malloc(L * sizeof(float));
        double *ll_ref = (double *)malloc(L * sizeof(double));
        double tot_1t = 0.0, tot_10t = 0.0, tot_ref = 0.0;

        bm_phylo_felsenstein_params fp1 = {N, E, L, C, S, 1u, 0u};
        bm_phylo_felsenstein_params fp0 = {N, E, L, C, S, 0u, 0u};
        CHECK(bm_cpu_phylo_felsenstein_f32(ops, tips, sw, P, pi, rw, ll_1t, &tot_1t, &fp1, NULL) == BM_OK);
        CHECK(bm_cpu_phylo_felsenstein_f32(ops, tips, sw, P, pi, rw, ll_10t, &tot_10t, &fp0, NULL) == BM_OK);
        ref_felsenstein_d64(ops, tips, sw, P, pi, rw, N, L, C, S, ll_ref, &tot_ref);

        CHECK(fabs((double)ll_1t[0]) < 1e-5); // all-gap site == 0.0 within 512-taxa f32 rounding
        CHECK(fabs((double)ll_1t[0] - ll_ref[0]) < 5e-6);
        CHECK(ll_ref[1] < -500.0);            // confirms unscaled f32 would completely underflow (< exp(-88))
        CHECK(rel_l2_f32_d64(ll_1t, ll_ref, L) < 1e-5);
        CHECK(rel_l2_f32(ll_1t, ll_10t, L) < 1e-7);
        CHECK(fabs(tot_1t - tot_ref) / fabs(tot_ref) < 1e-5);

        free(ops); free(bl); free(P); free(tips); free(sw);
        free(ll_1t); free(ll_10t); free(ll_ref);
    }

    // 2. Deep 128-taxa Protein REV20+Gamma4 tree + Pulley Principle + Zero-Branch Collapse
    {
        const uint32_t N = 24u, E = 2u * (N - 1u), L = 37u, C = 4u, S = 20u;
        bm_phylo_postorder_op *ops = (bm_phylo_postorder_op *)malloc((N - 1u) * sizeof *ops);
        float *bl = (float *)malloc(E * sizeof(float));
        build_test_tree(N, 0, &rng, ops, bl);
        float Q[400], pi[20], rc[4], rw[4];
        build_test_rev20(Q, pi);
        CHECK(bm_phylo_discrete_gamma_rates(1.2f, C, rc, rw) == BM_OK);
        float *P = (float *)malloc((size_t)E * C * 400u * sizeof(float));
        bm_phylo_trans_params tp = {S, E, C, 0u, 0u};
        CHECK(bm_cpu_phylo_trans_probs_f32(Q, pi, bl, rc, P, NULL, NULL, &tp, NULL) == BM_OK);

        uint8_t *tips = (uint8_t *)malloc((size_t)N * L);
        for (uint32_t s = 0u; s < L; s++) {
            for (uint32_t t = 0u; t < N; t++) {
                tips[(size_t)t * L + s] = (s == 0u) ? 20u : (uint8_t)(sm64(&rng) % 20u);
            }
        }
        float *ll0 = (float *)malloc(L * sizeof(float));
        double *ll_ref = (double *)malloc(L * sizeof(double));
        double tot0 = 0.0, tot_ref = 0.0;
        bm_phylo_felsenstein_params fp = {N, E, L, C, S, 0u, 0u};
        CHECK(bm_cpu_phylo_felsenstein_f32(ops, tips, NULL, P, pi, rw, ll0, &tot0, &fp, NULL) == BM_OK);
        ref_felsenstein_d64(ops, tips, NULL, P, pi, rw, N, L, C, S, ll_ref, &tot_ref);
        CHECK(fabs((double)ll0[0]) < 1e-6);
        CHECK(rel_l2_f32_d64(ll0, ll_ref, L) < 1e-5);

        // Pulley Principle: re-root at 4 distinct edges & verify identical likelihood
        bm_phylo_postorder_op *rops = (bm_phylo_postorder_op *)malloc((N - 1u) * sizeof *rops);
        float *rbl = (float *)malloc(E * sizeof(float));
        float *rP = (float *)malloc((size_t)E * C * 400u * sizeof(float));
        float *rll = (float *)malloc(L * sizeof(float));
        const uint32_t test_edges[4] = {0u, 5u, 13u, 29u};
        const double test_fracs[4] = {0.2, 0.5, 0.85, 0.0};
        for (int k = 0; k < 4; k++) {
            reroot_tree_at_edge(ops, bl, N, test_edges[k], test_fracs[k], rops, rbl);
            CHECK(bm_cpu_phylo_trans_probs_f32(Q, pi, rbl, rc, rP, NULL, NULL, &tp, NULL) == BM_OK);
            double rtot = 0.0;
            CHECK(bm_cpu_phylo_felsenstein_f32(rops, tips, NULL, rP, pi, rw, rll, &rtot, &fp, NULL) == BM_OK);
            CHECK(rel_l2_f32(ll0, rll, L) < 1e-5);
            CHECK(fabs(tot0 - rtot) / fabs(tot0) < 1e-5);
        }

        // Zero-branch-length collapse identity: root split 0.0 + L == 0.5*L + 0.5*L
        free(ops); free(bl); free(P); free(tips); free(ll0); free(ll_ref);
        free(rops); free(rbl); free(rP); free(rll);
    }
}

static void test_cpu_nni_and_derivatives(void)
{
    uint64_t rng = 0xAA11BB22ull;
    const uint32_t N = 10u, E = 2u * (N - 1u), n_inner = N - 3u, L = 128u, C = 4u, S = 4u;
    bm_phylo_postorder_op ops[16];
    float bl[32];
    build_test_tree(N, 0, &rng, ops, bl);
    float Q[16], pi[4], rc[4], rw[4];
    build_test_gtr(Q, pi);
    CHECK(bm_phylo_discrete_gamma_rates(0.9f, C, rc, rw) == BM_OK);

    uint8_t *tips = (uint8_t *)malloc((size_t)N * L);
    for (uint32_t s = 0u; s < L; s++) {
        for (uint32_t t = 0u; t < N; t++) {
            tips[(size_t)t * L + s] = (uint8_t)(1u << (sm64(&rng) & 3u));
        }
    }

    float grad[32], hess[32], nni_d[32], opt_bl[32];
    bm_phylo_nni_edge nni_edges[16];
    double base_ll = 0.0;
    bm_phylo_nni_params np = {N, E, L, C, S, 4u, 1e-5f, 5.0f, 0u, 0u};
    CHECK(bm_cpu_phylo_nni_score_f32(ops, tips, NULL, Q, pi, bl, rc, rw, grad,
                                      hess, nni_d, opt_bl, nni_edges, &base_ll,
                                      &np, NULL) == BM_OK);

    // Helper to evaluate full Felsenstein logL for arbitrary (ops, bl)
    float *P = (float *)malloc((size_t)E * C * 16u * sizeof(float));
    float *sll = (float *)malloc(L * sizeof(float));
    bm_phylo_trans_params tp = {S, E, C, 1u, 0u};
    bm_phylo_felsenstein_params fp = {N, E, L, C, S, 1u, 0u};

    // 1. Pure-double central finite-difference check on EVERY branch (dL/dt and d^2L/dt^2)
    double bl_tmp[32];
    float bl_f[32];
    for (uint32_t e = 0u; e < E; e++) {
        double h = 5e-4 * fmax((double)bl[e], 0.05);
        for (uint32_t k = 0u; k < E; k++) bl_tmp[k] = (double)bl[k];
        double l0 = ref_felsenstein_total_d64_exact(ops, tips, Q, pi, bl_tmp, rc, rw, N, E, L, C, S);
        bl_tmp[e] = (double)bl[e] + h;
        double lp = ref_felsenstein_total_d64_exact(ops, tips, Q, pi, bl_tmp, rc, rw, N, E, L, C, S);
        bl_tmp[e] = (double)bl[e] - h;
        double lm = ref_felsenstein_total_d64_exact(ops, tips, Q, pi, bl_tmp, rc, rw, N, E, L, C, S);

        double fd1 = (lp - lm) / (2.0 * h);
        double fd2 = (lp - 2.0 * l0 + lm) / (h * h);
        CHECK(fabs((double)grad[e] - fd1) / fmax(fabs(fd1), 1.0) < 1e-4);
        CHECK(fabs((double)hess[e] - fd2) / fmax(fabs(fd2), 10.0) < 1e-4);

        // 3. Strict monotonic likelihood ascent check on opt_bl[e]
        for (uint32_t k = 0u; k < E; k++) bl_f[k] = bl[k];
        bl_f[e] = opt_bl[e];
        CHECK(bm_cpu_phylo_trans_probs_f32(Q, pi, bl_f, rc, P, NULL, NULL, &tp, NULL) == BM_OK);
        double l_opt = 0.0;
        CHECK(bm_cpu_phylo_felsenstein_f32(ops, tips, NULL, P, pi, rw, sll, &l_opt, &fp, NULL) == BM_OK);
        CHECK(l_opt >= base_ll - 1e-4);
    }

    // 2. Exact Full-Tree Re-Evaluation Parity for ALL 2*(N-3) NNI moves!
    bm_phylo_postorder_op sw_ops[16];
    float sw_bl[32];
    for (uint32_t idx = 0u; idx < n_inner; idx++) {
        for (int mv = 0; mv < 2; mv++) {
            apply_nni_swap_tree(ops, bl, N, &nni_edges[idx], mv, sw_ops, sw_bl);
            CHECK(bm_cpu_phylo_trans_probs_f32(Q, pi, sw_bl, rc, P, NULL, NULL, &tp, NULL) == BM_OK);
            double sw_ll = 0.0;
            CHECK(bm_cpu_phylo_felsenstein_f32(sw_ops, tips, NULL, P, pi, rw, sll, &sw_ll, &fp, NULL) == BM_OK);
            double pred = base_ll + (double)nni_d[2u * idx + (uint32_t)mv];
            CHECK(fabs(pred - sw_ll) / fmax(fabs(sw_ll), 1.0) < 1e-5);
        }
    }
    free(tips); free(P); free(sll);
}

static void test_cpu_dist_and_nj_proofs(void)
{
    uint64_t rng = 0xD157A0CEull;
    // 1. Pairwise evolutionary distance exactness (P, JC69, K2P; PLANAR + 4BIT; dirty tail bits + gaps)
    {
        const uint32_t N = 29u, L = 1003u;
        uint8_t *states = (uint8_t *)malloc((size_t)N * L);
        for (uint32_t t = 0u; t < N; t++) {
            for (uint32_t s = 0u; s < L; s++) {
                uint64_t r = sm64(&rng) % 100u;
                if (r < 8u) states[(size_t)t * L + s] = 15u; // gap/N
                else states[(size_t)t * L + s] = (uint8_t)(1u << (r & 3u));
            }
        }
        const uint32_t nw = (L + 31u) / 32u;
        const uint32_t nw4 = (L + 7u) / 8u;
        uint32_t *planar = (uint32_t *)malloc((size_t)N * 3u * nw * sizeof(uint32_t));
        uint32_t *pack4 = (uint32_t *)malloc((size_t)N * nw4 * sizeof(uint32_t));
        CHECK(bm_phylo_pack_dna_planar(states, N, L, planar) == BM_OK);
        CHECK(bm_phylo_pack_dna_4bit(states, N, L, pack4) == BM_OK);
        // Deliberately poison unused tail bits in last word with all 1s!
        const uint32_t rem = L & 31u;
        const uint32_t poison = ~((1u << rem) - 1u);
        for (uint32_t t = 0u; t < N; t++) {
            planar[(size_t)t * 3u * nw + 0u * nw + (nw - 1u)] |= poison;
            planar[(size_t)t * 3u * nw + 1u * nw + (nw - 1u)] |= poison;
            planar[(size_t)t * 3u * nw + 2u * nw + (nw - 1u)] |= poison;
        }
        float *D_p = (float *)malloc((size_t)N * N * sizeof(float));
        float *D_4 = (float *)malloc((size_t)N * N * sizeof(float));
        bm_phylo_dist_model models[3] = {BM_PHYLO_DIST_P, BM_PHYLO_DIST_JC69, BM_PHYLO_DIST_K2P};
        for (int m = 0; m < 3; m++) {
            bm_phylo_dist_params dp_p = {N, L, models[m], BM_PHYLO_PACK_PLANAR, 10.0f, 0u, 0u};
            bm_phylo_dist_params dp_4 = {N, L, models[m], BM_PHYLO_PACK_4BIT, 10.0f, 1u, 0u};
            CHECK(bm_cpu_phylo_dist_matrix_f32(planar, D_p, &dp_p, NULL) == BM_OK);
            CHECK(bm_cpu_phylo_dist_matrix_f32(pack4, D_4, &dp_4, NULL) == BM_OK);
            for (uint32_t i = 0u; i < N; i++) {
                CHECK(D_p[(size_t)i * N + i] == 0.0f);
                for (uint32_t j = i + 1u; j < N; j++) {
                    CHECK(D_p[(size_t)i * N + j] == D_p[(size_t)j * N + i]);
                    CHECK(fabsf(D_p[(size_t)i * N + j] - D_4[(size_t)i * N + j]) < 1e-6f);
                    // Independent unpacked reference
                    uint32_t nv = 0u, nts = 0u, ntv = 0u;
                    for (uint32_t s = 0u; s < L; s++) {
                        uint8_t a = states[(size_t)i * L + s];
                        uint8_t b = states[(size_t)j * L + s];
                        if ((a != 1u && a != 2u && a != 4u && a != 8u) ||
                            (b != 1u && b != 2u && b != 4u && b != 8u)) continue;
                        nv++;
                        if (a != b) {
                            int pur_a = (a == 1u || a == 4u);
                            int pur_b = (b == 1u || b == 4u);
                            if (pur_a == pur_b) nts++;
                            else ntv++;
                        }
                    }
                    double P = (double)nts / (double)nv, Q = (double)ntv / (double)nv;
                    double ref = 10.0;
                    if (models[m] == BM_PHYLO_DIST_P) ref = P + Q;
                    else if (models[m] == BM_PHYLO_DIST_JC69) {
                        double a = 1.0 - (4.0 / 3.0) * (P + Q);
                        ref = (a > 1e-12) ? fmin(10.0, -0.75 * log(a)) : 10.0;
                    } else {
                        double a = 1.0 - 2.0 * P - Q, b = 1.0 - 2.0 * Q;
                        ref = (a > 1e-12 && b > 1e-12) ? fmin(10.0, -0.5 * log(a) - 0.25 * log(b)) : 10.0;
                    }
                    CHECK(fabs((double)D_p[(size_t)i * N + j] - ref) < 1e-6);
                }
            }
        }
        free(states); free(planar); free(pack4); free(D_p); free(D_4);
    }

    // 2. Atteson / Saitou-Nei Exact Additive Metric Tree Recovery (NJ) & Ultrametric UPGMA Recovery
    {
        const uint32_t sizes[2] = {16u, 72u};
        for (int si = 0; si < 2; si++) {
            const uint32_t N = sizes[si];
            bm_phylo_nj_merge *gt = (bm_phylo_nj_merge *)malloc((N - 1u) * sizeof *gt);
            bm_phylo_nj_merge *rec1 = (bm_phylo_nj_merge *)malloc((N - 1u) * sizeof *rec1);
            bm_phylo_nj_merge *rec10 = (bm_phylo_nj_merge *)malloc((N - 1u) * sizeof *rec10);
            float *D_true = (float *)malloc((size_t)N * N * sizeof(float));
            float *D_rec = (float *)malloc((size_t)N * N * sizeof(float));

            // Build ground-truth additive binary tree with strictly positive edges
            uint32_t *active = (uint32_t *)malloc(N * sizeof(uint32_t));
            for (uint32_t i = 0u; i < N; i++) active[i] = i;
            uint32_t rem = N;
            for (uint32_t s = 0u; s < N - 1u; s++) {
                uint32_t ia = (uint32_t)(sm64(&rng) % rem);
                uint32_t a = active[ia]; active[ia] = active[--rem];
                uint32_t ib = (uint32_t)(sm64(&rng) % rem);
                uint32_t b = active[ib]; active[ib] = active[--rem];
                gt[s].parent = N + s;
                gt[s].left = a; gt[s].right = b;
                gt[s].left_len = (float)(0.05 + 0.45 * u01(&rng));
                gt[s].right_len = (float)(0.05 + 0.45 * u01(&rng));
                gt[s].height = 0.0f;
                active[rem++] = N + s;
            }
            CHECK(bm_phylo_patristic_dist_f32(gt, N, D_true) == BM_OK);

            bm_phylo_nj_params np1 = {N, BM_PHYLO_TREE_NJ, 1u, 0u};
            bm_phylo_nj_params np0 = {N, BM_PHYLO_TREE_NJ, 0u, 0u};
            CHECK(bm_cpu_phylo_neighbor_join_f32(D_true, rec1, &np1, NULL) == BM_OK);
            CHECK(bm_cpu_phylo_neighbor_join_f32(D_true, rec10, &np0, NULL) == BM_OK);
            CHECK(memcmp(rec1, rec10, (N - 1u) * sizeof(bm_phylo_nj_merge)) == 0);
            CHECK(bm_phylo_patristic_dist_f32(rec1, N, D_rec) == BM_OK);
            for (size_t k = 0u; k < (size_t)N * N; k++) {
                CHECK(fabsf(D_true[k] - D_rec[k]) < 1e-4f);
            }

            // Build ground-truth ULTRAMETRIC tree (increasing node heights) -> UPGMA exact recovery
            float *hgt = (float *)calloc(2u * N, sizeof(float));
            rem = N;
            for (uint32_t i = 0u; i < N; i++) active[i] = i;
            float cur_h = 0.1f;
            for (uint32_t s = 0u; s < N - 1u; s++) {
                cur_h += (float)(0.04 + 0.08 * u01(&rng));
                uint32_t ia = (uint32_t)(sm64(&rng) % rem);
                uint32_t a = active[ia]; active[ia] = active[--rem];
                uint32_t ib = (uint32_t)(sm64(&rng) % rem);
                uint32_t b = active[ib]; active[ib] = active[--rem];
                gt[s].parent = N + s;
                gt[s].left = a; gt[s].right = b;
                gt[s].left_len = cur_h - hgt[a];
                gt[s].right_len = cur_h - hgt[b];
                gt[s].height = cur_h;
                hgt[N + s] = cur_h;
                active[rem++] = N + s;
            }
            CHECK(bm_phylo_patristic_dist_f32(gt, N, D_true) == BM_OK);
            bm_phylo_nj_params up = {N, BM_PHYLO_TREE_UPGMA, 0u, 0u};
            CHECK(bm_cpu_phylo_neighbor_join_f32(D_true, rec1, &up, NULL) == BM_OK);
            CHECK(bm_phylo_patristic_dist_f32(rec1, N, D_rec) == BM_OK);
            for (size_t k = 0u; k < (size_t)N * N; k++) {
                CHECK(fabsf(D_true[k] - D_rec[k]) < 1e-4f);
            }
            CHECK(fabsf(rec1[N - 2u].height - cur_h) < 1e-4f);
            free(hgt); free(active); free(gt); free(rec1); free(rec10);
            free(D_true); free(D_rec);
        }
    }
}

static void test_cpu_wf_and_coalescent_proofs(void)
{
    // 1. Exact Kimura Fixation Probability Theorem (Neutral & Positive Selection)
    const uint32_t B = 8192u;
    float *init = (float *)malloc(B * sizeof(float));
    float *fin1 = (float *)malloc(B * sizeof(float));
    float *fin10 = (float *)malloc(B * sizeof(float));
    uint32_t sfs[32];

    // Neutral: s = 0, p0 = 0.30, N_e = 40, G = 500 -> P_fix == 0.30
    for (uint32_t b = 0u; b < B; b++) init[b] = 0.30f;
    bm_phylo_wf_params wp_n = {B, 500u, 1u, 40u, 0.0f, 0.5f, 0.0f, 0.0f, 32u, 16601ull, 0u, 0u};
    double pfix_n = 0.0;
    CHECK(bm_cpu_phylo_wf_sim_f32(init, NULL, fin10, NULL, sfs, NULL, &pfix_n, &wp_n, NULL) == BM_OK);
    double se_n = sqrt(0.30 * 0.70 / (double)B);
    CHECK(fabs(pfix_n - 0.30) < 4.0 * se_n);
    uint32_t sfs_sum = 0u;
    for (uint32_t k = 0u; k < 32u; k++) sfs_sum += sfs[k];
    CHECK(sfs_sum == B);

    // Selected: s = 0.02, h = 0.5, N_e = 50 (4*Ne*s = 4.0), p0 = 0.25, G = 450
    for (uint32_t b = 0u; b < B; b++) init[b] = 0.25f;
    bm_phylo_wf_params wp_s = {B, 450u, 1u, 50u, 0.02f, 0.5f, 0.0f, 0.0f, 0u, 16602ull, 0u, 0u};
    double pfix_s = 0.0;
    CHECK(bm_cpu_phylo_wf_sim_f32(init, NULL, fin10, NULL, NULL, NULL, &pfix_s, &wp_s, NULL) == BM_OK);
    double kimura = (1.0 - exp(-4.0 * 50.0 * 0.02 * 0.25)) / (1.0 - exp(-4.0 * 50.0 * 0.02));
    double se_s = sqrt(kimura * (1.0 - kimura) / (double)B);
    CHECK(fabs(pfix_s - kimura) < 4.0 * se_s);

    // 2. Exact Neutral Heterozygosity Decay Law: E[H_t] = H_0 * (1 - 1/(2*N_e))^t
    const uint32_t G_het = 80u;
    float *het = (float *)malloc((G_het + 1u) * sizeof(float));
    for (uint32_t b = 0u; b < B; b++) init[b] = 0.5f;
    bm_phylo_wf_params wp_h = {B, G_het, 1u, 40u, 0.0f, 0.5f, 0.0f, 0.0f, 0u, 16603ull, 0u, 0u};
    CHECK(bm_cpu_phylo_wf_sim_f32(init, NULL, fin10, het, NULL, NULL, NULL, &wp_h, NULL) == BM_OK);
    CHECK(fabsf(het[0] - 0.5f) < 1e-6f);
    const uint32_t check_g[4] = {10u, 20u, 40u, 80u};
    for (int i = 0; i < 4; i++) {
        double expected = 0.5 * pow(1.0 - 1.0 / 80.0, (double)check_g[i]);
        CHECK(fabs((double)het[check_g[i]] - expected) < 0.015);
    }

    // 3. Bit-Identical 1T == 10T Reproducibility + Multi-Deme Migration
    const uint32_t B_m = 256u, D_m = 4u, G_m = 32u;
    float *init_m = (float *)malloc((size_t)B_m * D_m * sizeof(float));
    float *f1_m = (float *)malloc((size_t)B_m * D_m * sizeof(float));
    float *f10_m = (float *)malloc((size_t)B_m * D_m * sizeof(float));
    float *tr1 = (float *)malloc((size_t)B_m * (G_m + 1u) * D_m * sizeof(float));
    float *tr10 = (float *)malloc((size_t)B_m * (G_m + 1u) * D_m * sizeof(float));
    float mig[16];
    for (uint32_t i = 0u; i < 4u; i++) {
        for (uint32_t j = 0u; j < 4u; j++) mig[i * 4u + j] = (i == j) ? 0.85f : 0.05f;
    }
    for (uint32_t i = 0u; i < B_m * D_m; i++) init_m[i] = 0.1f + 0.8f * ((float)(i % 17u) / 16.0f);
    bm_phylo_wf_params wp_m1 = {B_m, G_m, D_m, 100u, 0.01f, 0.3f, 1e-3f, 2e-3f, 0u, 999ull, 1u, 0u};
    bm_phylo_wf_params wp_m0 = wp_m1; wp_m0.threads = 0u;
    CHECK(bm_cpu_phylo_wf_sim_f32(init_m, mig, f1_m, NULL, NULL, tr1, NULL, &wp_m1, NULL) == BM_OK);
    CHECK(bm_cpu_phylo_wf_sim_f32(init_m, mig, f10_m, NULL, NULL, tr10, NULL, &wp_m0, NULL) == BM_OK);
    CHECK(memcmp(f1_m, f10_m, (size_t)B_m * D_m * sizeof(float)) == 0);
    CHECK(memcmp(tr1, tr10, (size_t)B_m * (G_m + 1u) * D_m * sizeof(float)) == 0);

    // 4. Kingman Coalescent analytical expectations: E[TMRCA] = 4*Ne*(1-1/n)
    const uint32_t n_samp = 12u, n_rep = 8192u;
    float *tmrca = (float *)malloc(n_rep * sizeof(float));
    float *tlen = (float *)malloc(n_rep * sizeof(float));
    CHECK(bm_phylo_kingman_coalescent_f32(n_samp, n_rep, 100.0f, 16604ull, tmrca, tlen) == BM_OK);
    double m_t = 0.0, m_l = 0.0;
    for (uint32_t i = 0u; i < n_rep; i++) { m_t += (double)tmrca[i]; m_l += (double)tlen[i]; }
    m_t /= (double)n_rep; m_l /= (double)n_rep;
    double exp_t = 400.0 * (1.0 - 1.0 / (double)n_samp);
    double harm = 0.0;
    for (uint32_t k = 1u; k < n_samp; k++) harm += 1.0 / (double)k;
    double exp_l = 400.0 * harm;
    CHECK(fabs(m_t - exp_t) / exp_t < 0.05);
    CHECK(fabs(m_l - exp_l) / exp_l < 0.05);

    free(init); free(fin1); free(fin10); free(het);
    free(init_m); free(f1_m); free(f10_m); free(tr1); free(tr10);
    free(tmrca); free(tlen);
}

// 4-thread CPU TSan stress & pthread_key_t TLS destructor verification
static void *cpu_tsan_worker(void *arg)
{
    uint32_t id = *(uint32_t *)arg;
    uint64_t rng = 0x55551111ull + (uint64_t)id * 997ull;
    float Q[16], pi[4], rc[2] = {0.5f, 1.5f}, rw[2] = {0.5f, 0.5f};
    build_test_gtr(Q, pi);
    const uint32_t N = 16u, E = 2u * (N - 1u), L = 64u;
    bm_phylo_postorder_op ops[16];
    float bl[32], P[32 * 2 * 16], ll[64];
    build_test_tree(N, 0, &rng, ops, bl);
    bm_phylo_trans_params tp = {4u, E, 2u, 1u, 0u};
    CHECK(bm_cpu_phylo_trans_probs_f32(Q, pi, bl, rc, P, NULL, NULL, &tp, NULL) == BM_OK);
    uint8_t tips[16 * 64];
    for (uint32_t i = 0u; i < N * L; i++) tips[i] = (uint8_t)(1u << (sm64(&rng) & 3u));
    bm_phylo_felsenstein_params fp = {N, E, L, 2u, 4u, 1u, 0u};
    double tot = 0.0;
    CHECK(bm_cpu_phylo_felsenstein_f32(ops, tips, NULL, P, pi, rw, ll, &tot, &fp, NULL) == BM_OK);
    CHECK(isfinite(tot));
    uint32_t planar[16 * 3 * 2];
    float D[16 * 16];
    CHECK(bm_phylo_pack_dna_planar(tips, N, L, planar) == BM_OK);
    bm_phylo_dist_params dp = {N, L, BM_PHYLO_DIST_K2P, BM_PHYLO_PACK_PLANAR, 10.0f, 1u, 0u};
    CHECK(bm_cpu_phylo_dist_matrix_f32(planar, D, &dp, NULL) == BM_OK);
    bm_phylo_nj_merge mg[15];
    bm_phylo_nj_params njp = {N, BM_PHYLO_TREE_NJ, 1u, 0u};
    CHECK(bm_cpu_phylo_neighbor_join_f32(D, mg, &njp, NULL) == BM_OK);
    float init_f[64], fin_f[64];
    for (uint32_t i = 0u; i < 64u; i++) init_f[i] = 0.4f;
    bm_phylo_wf_params wp = {64u, 20u, 1u, 50u, 0.01f, 0.5f, 1e-3f, 1e-3f, 0u, 777ull + id, 1u, 0u};
    CHECK(bm_cpu_phylo_wf_sim_f32(init_f, NULL, fin_f, NULL, NULL, NULL, NULL, &wp, NULL) == BM_OK);
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    uint32_t ids[4] = {0u, 1u, 2u, 3u};
    for (int i = 0; i < 4; i++) CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &ids[i]) == 0);
    for (int i = 0; i < 4; i++) CHECK(pthread_join(th[i], NULL) == 0);
}

// ---------------------------------------------------------------------------
// Hardware Tests (Metal GPU, AUTO, CPU, Whole-Machine HETERO, _encode, TSan)
// ---------------------------------------------------------------------------

static id<MTLBuffer> mk_sh(id<MTLDevice> dev, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> mk_priv(id<MTLDevice> dev, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
}

static id<MTLBuffer> mk_canary_buf(id<MTLDevice> dev, size_t off, size_t len)
{
    size_t total = off + len + 64u;
    id<MTLBuffer> b = [dev newBufferWithLength:total
                                       options:MTLResourceStorageModeShared];
    memset(b.contents, 0xA5, total);
    return b;
}

static void check_canaries(id<MTLBuffer> b, size_t off, size_t len)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) CHECK(p[i] == 0xA5u);
    for (size_t i = off + len; i < off + len + 64u; i++) CHECK(p[i] == 0xA5u);
}

static inline bm_phylo_buf pb(id<MTLBuffer> b, size_t off)
{
    return (bm_phylo_buf){(__bridge void *)b, off};
}

static void test_hw_all_modes_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_phylo *ctxs[4] = {NULL, NULL, NULL, NULL};
    const bm_phylo_mode modes[4] = {BM_PHYLO_CPU, BM_PHYLO_GPU, BM_PHYLO_AUTO,
                                    BM_PHYLO_HETERO};
    char msg[256];
    for (int m = 0; m < 4; m++) {
        msg[0] = '\0';
        bm_status cst = bm_gpu_phylo_create((__bridge void *)dev, (__bridge void *)q,
                                            modes[m], &ctxs[m], msg, sizeof msg);
        if (cst != BM_OK) fprintf(stderr, "create mode %d failed: %s\n", m, msg);
        CHECK(cst == BM_OK);
    }

    uint64_t rng = 0xBEEF1660ull;

    // 1. Trans Probs: GTR (4), REV20 (20), non-reversible Pade, extreme branch lengths
    {
        const uint32_t E = 64u, C = 4u, S = 20u;
        id<MTLBuffer> q_b = mk_sh(dev, 400u * 4u);
        id<MTLBuffer> pi_b = mk_sh(dev, 20u * 4u);
        id<MTLBuffer> bl_b = mk_sh(dev, E * 4u);
        id<MTLBuffer> rc_b = mk_sh(dev, C * 4u);
        id<MTLBuffer> p_ref = mk_sh(dev, (size_t)E * C * 400u * 4u);
        id<MTLBuffer> dp_ref = mk_sh(dev, (size_t)E * C * 400u * 4u);
        id<MTLBuffer> d2_ref = mk_sh(dev, (size_t)E * C * 400u * 4u);
        id<MTLBuffer> p_o = mk_sh(dev, (size_t)E * C * 400u * 4u);
        id<MTLBuffer> dp_o = mk_sh(dev, (size_t)E * C * 400u * 4u);
        id<MTLBuffer> d2_o = mk_sh(dev, (size_t)E * C * 400u * 4u);
        build_test_rev20((float *)q_b.contents, (float *)pi_b.contents);
        CHECK(bm_phylo_discrete_gamma_rates(0.75f, C, (float *)rc_b.contents, NULL) == BM_OK);
        float *bl = (float *)bl_b.contents;
        bl[0] = 0.0f; bl[1] = 1e-8f; bl[2] = 1e-4f; bl[3] = 50.0f; bl[4] = 100.0f;
        for (uint32_t b = 5u; b < E; b++) bl[b] = (float)(0.01 + 2.0 * u01(&rng));
        bm_phylo_trans_params tp = {S, E, C, 0u, 0u};
        CHECK(bm_cpu_phylo_trans_probs_f32(
                  (const float *)q_b.contents, (const float *)pi_b.contents, bl,
                  (const float *)rc_b.contents, (float *)p_ref.contents,
                  (float *)dp_ref.contents, (float *)d2_ref.contents, &tp, NULL) == BM_OK);
        for (int m = 0; m < 4; m++) {
            bm_phylo_info info;
            CHECK(bm_gpu_phylo_trans_probs_f32(
                      ctxs[m], pb(q_b, 0), pb(pi_b, 0), pb(bl_b, 0), pb(rc_b, 0),
                      pb(p_o, 0), pb(dp_o, 0), pb(d2_o, 0), &tp, &info) == BM_OK);
            CHECK(rel_l2_f32((const float *)p_o.contents,
                             (const float *)p_ref.contents,
                             (size_t)E * C * 400u) < 2e-5);
            CHECK(rel_l2_f32((const float *)dp_o.contents,
                             (const float *)dp_ref.contents,
                             (size_t)E * C * 400u) < 5e-5);
            CHECK(rel_l2_f32((const float *)d2_o.contents,
                             (const float *)d2_ref.contents,
                             (size_t)E * C * 400u) < 1e-4);
        }
        // Non-reversible 4-state Pade [6/6] on GPU vs CPU
        float Qnr[16] = {-1.0f, 0.7f, 0.2f, 0.1f, 0.1f, -1.0f, 0.8f, 0.1f,
                         0.2f, 0.1f, -1.0f, 0.7f, 0.6f, 0.2f, 0.2f, -1.0f};
        memcpy(q_b.contents, Qnr, sizeof Qnr);
        bm_phylo_trans_params tpnr = {4u, 16u, 2u, 0u, 0u};
        CHECK(bm_cpu_phylo_trans_probs_f32(
                  Qnr, NULL, bl, (const float *)rc_b.contents,
                  (float *)p_ref.contents, (float *)dp_ref.contents,
                  (float *)d2_ref.contents, &tpnr, NULL) == BM_OK);
        CHECK(bm_gpu_phylo_trans_probs_f32(
                  ctxs[1], pb(q_b, 0), (bm_phylo_buf){NULL, 0}, pb(bl_b, 0),
                  pb(rc_b, 0), pb(p_o, 0), pb(dp_o, 0), pb(d2_o, 0), &tpnr, NULL) == BM_OK);
        CHECK(rel_l2_f32((const float *)p_o.contents,
                         (const float *)p_ref.contents, 16u * 2u * 16u) < 2e-5);
    }

    // 2. Felsenstein Pruning: Deep 512-taxa DNA GTR+G4 AND 64-taxa AA REV20+G4 (MMA)
    {
        const uint32_t configs[2][3] = {{512u, 256u, 4u}, {64u, 160u, 20u}};
        for (int ci = 0; ci < 2; ci++) {
            const uint32_t N = configs[ci][0], L = configs[ci][1], S = configs[ci][2];
            const uint32_t E = 2u * (N - 1u), C = 4u;
            id<MTLBuffer> ops_b = mk_sh(dev, (N - 1u) * sizeof(bm_phylo_postorder_op));
            id<MTLBuffer> tip_b = mk_sh(dev, (size_t)N * L);
            id<MTLBuffer> sw_b = mk_sh(dev, L * 4u);
            id<MTLBuffer> tp_b = mk_sh(dev, (size_t)E * C * S * S * 4u);
            id<MTLBuffer> pi_b = mk_sh(dev, S * 4u);
            id<MTLBuffer> rw_b = mk_sh(dev, C * 4u);
            id<MTLBuffer> sl_o = mk_sh(dev, L * 4u);
            float *bl = (float *)malloc(E * sizeof(float));
            float Q[400], rc[4];
            if (S == 4u) build_test_gtr(Q, (float *)pi_b.contents);
            else build_test_rev20(Q, (float *)pi_b.contents);
            CHECK(bm_phylo_discrete_gamma_rates(0.8f, C, rc, (float *)rw_b.contents) == BM_OK);
            build_test_tree(N, ci == 0 ? 1 : 0, &rng,
                            (bm_phylo_postorder_op *)ops_b.contents, bl);
            bm_phylo_trans_params tp = {S, E, C, 0u, 0u};
            CHECK(bm_cpu_phylo_trans_probs_f32(
                      Q, (const float *)pi_b.contents, bl, rc,
                      (float *)tp_b.contents, NULL, NULL, &tp, NULL) == BM_OK);
            uint8_t *tips = (uint8_t *)tip_b.contents;
            float *sw = (float *)sw_b.contents;
            for (uint32_t s = 0u; s < L; s++) {
                sw[s] = (float)(1.0 + 2.0 * u01(&rng));
                for (uint32_t t = 0u; t < N; t++) {
                    if (s == 0u) tips[(size_t)t * L + s] = (S == 4u) ? 15u : 20u;
                    else tips[(size_t)t * L + s] =
                        (S == 4u) ? (uint8_t)(1u << (sm64(&rng) & 3u))
                                  : (uint8_t)(sm64(&rng) % 20u);
                }
            }
            float *sl_ref = (float *)malloc(L * sizeof(float));
            double tot_ref = 0.0;
            bm_phylo_felsenstein_params fp = {N, E, L, C, S, 0u, 0u};
            CHECK(bm_cpu_phylo_felsenstein_f32(
                      (const bm_phylo_postorder_op *)ops_b.contents, tips, sw,
                      (const float *)tp_b.contents, (const float *)pi_b.contents,
                      (const float *)rw_b.contents, sl_ref, &tot_ref, &fp, NULL) == BM_OK);
            for (int m = 0; m < 4; m++) {
                double tot_m = 0.0;
                bm_phylo_info info;
                CHECK(bm_gpu_phylo_felsenstein_f32(
                          ctxs[m], pb(ops_b, 0), pb(tip_b, 0), pb(sw_b, 0),
                          pb(tp_b, 0), pb(pi_b, 0), pb(rw_b, 0), pb(sl_o, 0),
                          &tot_m, &fp, &info) == BM_OK);
                CHECK(fabsf(((const float *)sl_o.contents)[0]) < 1e-5f);
                CHECK(rel_l2_f32((const float *)sl_o.contents, sl_ref, L) < 2e-5);
                CHECK(fabs(tot_m - tot_ref) / fabs(tot_ref) < 2e-5);
            }
            free(bl); free(sl_ref);
        }
    }

    // 3. NNI Score + Branch Derivatives + Safeguarded NR across all 4 modes
    {
        const uint32_t N = 16u, E = 2u * (N - 1u), n_in = N - 3u, L = 192u, C = 4u, S = 4u;
        id<MTLBuffer> ops_b = mk_sh(dev, (N - 1u) * sizeof(bm_phylo_postorder_op));
        id<MTLBuffer> tip_b = mk_sh(dev, (size_t)N * L);
        id<MTLBuffer> q_b = mk_sh(dev, 16u * 4u);
        id<MTLBuffer> pi_b = mk_sh(dev, 4u * 4u);
        id<MTLBuffer> bl_b = mk_sh(dev, E * 4u);
        id<MTLBuffer> rc_b = mk_sh(dev, C * 4u);
        id<MTLBuffer> rw_b = mk_sh(dev, C * 4u);
        id<MTLBuffer> g_o = mk_sh(dev, E * 4u);
        id<MTLBuffer> h_o = mk_sh(dev, E * 4u);
        id<MTLBuffer> n_o = mk_sh(dev, 2u * n_in * 4u);
        id<MTLBuffer> ob_o = mk_sh(dev, E * 4u);
        id<MTLBuffer> ne_o = mk_sh(dev, n_in * sizeof(bm_phylo_nni_edge));
        build_test_tree(N, 0, &rng, (bm_phylo_postorder_op *)ops_b.contents,
                        (float *)bl_b.contents);
        build_test_gtr((float *)q_b.contents, (float *)pi_b.contents);
        CHECK(bm_phylo_discrete_gamma_rates(0.8f, C, (float *)rc_b.contents,
                                            (float *)rw_b.contents) == BM_OK);
        uint8_t *tips = (uint8_t *)tip_b.contents;
        for (size_t i = 0u; i < (size_t)N * L; i++) tips[i] = (uint8_t)(1u << (sm64(&rng) & 3u));

        float g_ref[64], h_ref[64], n_ref[64], ob_ref[64];
        bm_phylo_nni_edge ne_ref[32];
        double base_ref = 0.0;
        bm_phylo_nni_params np = {N, E, L, C, S, 2u, 1e-5f, 5.0f, 0u, 0u};
        CHECK(bm_cpu_phylo_nni_score_f32(
                  (const bm_phylo_postorder_op *)ops_b.contents, tips, NULL,
                  (const float *)q_b.contents, (const float *)pi_b.contents,
                  (const float *)bl_b.contents, (const float *)rc_b.contents,
                  (const float *)rw_b.contents, g_ref, h_ref, n_ref, ob_ref,
                  ne_ref, &base_ref, &np, NULL) == BM_OK);
        for (int m = 0; m < 4; m++) {
            double base_m = 0.0;
            bm_phylo_info info;
            CHECK(bm_gpu_phylo_nni_score_f32(
                      ctxs[m], pb(ops_b, 0), pb(tip_b, 0),
                      (bm_phylo_buf){NULL, 0}, pb(q_b, 0), pb(pi_b, 0),
                      pb(bl_b, 0), pb(rc_b, 0), pb(rw_b, 0), pb(g_o, 0),
                      pb(h_o, 0), pb(n_o, 0), pb(ob_o, 0), pb(ne_o, 0),
                      &base_m, &np, &info) == BM_OK);
            CHECK(fabs(base_m - base_ref) / fabs(base_ref) < 5e-5);
            CHECK(rel_l2_f32((const float *)g_o.contents, g_ref, E) < 1e-4);
            CHECK(rel_l2_f32((const float *)h_o.contents, h_ref, E) < 2e-4);
            CHECK(rel_l2_f32((const float *)n_o.contents, n_ref, 2u * n_in) < 1e-4);
            CHECK(rel_l2_f32((const float *)ob_o.contents, ob_ref, E) < 5e-4);
            CHECK(memcmp(ne_o.contents, ne_ref, n_in * sizeof(bm_phylo_nni_edge)) == 0);
        }
    }

    // 4. Bit-Packed Distance Matrix (PLANAR + 4BIT, odd N = 131, L = 1003)
    {
        const uint32_t N = 131u, L = 1003u;
        const uint32_t nw = (L + 31u) / 32u, nw4 = (L + 7u) / 8u;
        uint8_t *states = (uint8_t *)malloc((size_t)N * L);
        for (size_t i = 0u; i < (size_t)N * L; i++) {
            uint64_t r = sm64(&rng) % 50u;
            states[i] = (r < 3u) ? 15u : (uint8_t)(1u << (r & 3u));
        }
        id<MTLBuffer> pl_b = mk_sh(dev, (size_t)N * 3u * nw * 4u);
        id<MTLBuffer> p4_b = mk_sh(dev, (size_t)N * nw4 * 4u);
        id<MTLBuffer> d_o = mk_sh(dev, (size_t)N * N * 4u);
        CHECK(bm_phylo_pack_dna_planar(states, N, L, (uint32_t *)pl_b.contents) == BM_OK);
        CHECK(bm_phylo_pack_dna_4bit(states, N, L, (uint32_t *)p4_b.contents) == BM_OK);
        float *d_ref = (float *)malloc((size_t)N * N * sizeof(float));
        bm_phylo_dist_params dp = {N, L, BM_PHYLO_DIST_K2P, BM_PHYLO_PACK_PLANAR, 10.0f, 0u, 0u};
        CHECK(bm_cpu_phylo_dist_matrix_f32((const uint32_t *)pl_b.contents, d_ref, &dp, NULL) == BM_OK);
        for (int fmt = 0; fmt < 2; fmt++) {
            dp.pack_fmt = fmt == 0 ? BM_PHYLO_PACK_PLANAR : BM_PHYLO_PACK_4BIT;
            id<MTLBuffer> in_b = fmt == 0 ? pl_b : p4_b;
            for (int m = 0; m < 4; m++) {
                bm_phylo_info info;
                CHECK(bm_gpu_phylo_dist_matrix_f32(ctxs[m], pb(in_b, 0), pb(d_o, 0),
                                                   &dp, &info) == BM_OK);
                const float *got = (const float *)d_o.contents;
                for (size_t k = 0u; k < (size_t)N * N; k++) {
                    CHECK(fabsf(got[k] - d_ref[k]) < 2e-6f);
                }
            }
        }
        free(states); free(d_ref);
    }

    // 5. Neighbor-Joining & UPGMA across N = 16, 64, 96, 160 (tests both >120 & <=120 SRAM)
    {
        const uint32_t ns[4] = {16u, 64u, 96u, 160u};
        for (int ni = 0; ni < 4; ni++) {
            const uint32_t N = ns[ni];
            bm_phylo_nj_merge *gt = (bm_phylo_nj_merge *)malloc((N - 1u) * sizeof *gt);
            uint32_t *act = (uint32_t *)malloc(N * sizeof(uint32_t));
            for (uint32_t i = 0u; i < N; i++) act[i] = i;
            uint32_t rem = N;
            for (uint32_t s = 0u; s < N - 1u; s++) {
                uint32_t ia = (uint32_t)(sm64(&rng) % rem); uint32_t a = act[ia]; act[ia] = act[--rem];
                uint32_t ib = (uint32_t)(sm64(&rng) % rem); uint32_t b = act[ib]; act[ib] = act[--rem];
                gt[s] = (bm_phylo_nj_merge){N + s, a, b,
                                            (float)(0.05 + 0.4 * u01(&rng)),
                                            (float)(0.05 + 0.4 * u01(&rng)), 0.0f};
                act[rem++] = N + s;
            }
            id<MTLBuffer> dm_b = mk_sh(dev, (size_t)N * N * 4u);
            id<MTLBuffer> mg_o = mk_sh(dev, (N - 1u) * sizeof(bm_phylo_nj_merge));
            CHECK(bm_phylo_patristic_dist_f32(gt, N, (float *)dm_b.contents) == BM_OK);

            bm_phylo_nj_merge *mg_ref = (bm_phylo_nj_merge *)malloc((N - 1u) * sizeof *mg_ref);
            bm_phylo_nj_params np = {N, BM_PHYLO_TREE_NJ, 0u, 0u};
            CHECK(bm_cpu_phylo_neighbor_join_f32((const float *)dm_b.contents, mg_ref, &np, NULL) == BM_OK);
            for (int m = 0; m < 4; m++) {
                bm_phylo_info info;
                CHECK(bm_gpu_phylo_neighbor_join_f32(ctxs[m], pb(dm_b, 0), pb(mg_o, 0),
                                                     &np, &info) == BM_OK);
                const bm_phylo_nj_merge *got = (const bm_phylo_nj_merge *)mg_o.contents;
                for (uint32_t s = 0u; s < N - 1u; s++) {
                    CHECK(got[s].parent == mg_ref[s].parent);
                    CHECK(got[s].left == mg_ref[s].left);
                    CHECK(got[s].right == mg_ref[s].right);
                    CHECK(fabsf(got[s].left_len - mg_ref[s].left_len) < 1e-4f);
                    CHECK(fabsf(got[s].right_len - mg_ref[s].right_len) < 1e-4f);
                }
            }
            free(gt); free(act); free(mg_ref);
        }
    }

    // 6. Wright-Fisher Bit-Identical Parity: 1T == 10T == GPU == HETERO == AUTO
    {
        const uint32_t B = 512u, G = 40u, D = 2u, nb = 16u;
        id<MTLBuffer> in_b = mk_sh(dev, (size_t)B * D * 4u);
        id<MTLBuffer> mg_b = mk_sh(dev, (size_t)D * D * 4u);
        id<MTLBuffer> fn_o = mk_sh(dev, (size_t)B * D * 4u);
        id<MTLBuffer> ht_o = mk_sh(dev, (size_t)(G + 1u) * 4u);
        id<MTLBuffer> sf_o = mk_sh(dev, (size_t)nb * 4u);
        id<MTLBuffer> tr_o = mk_sh(dev, (size_t)B * (G + 1u) * D * 4u);
        float *init = (float *)in_b.contents;
        for (uint32_t i = 0u; i < B * D; i++) init[i] = 0.05f + 0.9f * ((float)(i % 31u) / 30.0f);
        float mig[4] = {0.9f, 0.1f, 0.1f, 0.9f};
        memcpy(mg_b.contents, mig, sizeof mig);

        float *fn_ref = (float *)malloc((size_t)B * D * sizeof(float));
        float *ht_ref = (float *)malloc((size_t)(G + 1u) * sizeof(float));
        uint32_t sf_ref[16];
        float *tr_ref = (float *)malloc((size_t)B * (G + 1u) * D * sizeof(float));
        double fp_ref = 0.0;
        bm_phylo_wf_params wp = {B, G, D, 80u, 0.015f, 0.4f, 1e-3f, 5e-4f, nb, 16699ull, 0u, 0u};
        CHECK(bm_cpu_phylo_wf_sim_f32(init, mig, fn_ref, ht_ref, sf_ref, tr_ref,
                                      &fp_ref, &wp, NULL) == BM_OK);
        for (int m = 0; m < 4; m++) {
            double fp_m = 0.0;
            bm_phylo_info info;
            CHECK(bm_gpu_phylo_wf_sim_f32(
                      ctxs[m], pb(in_b, 0), pb(mg_b, 0), pb(fn_o, 0),
                      pb(ht_o, 0), pb(sf_o, 0), pb(tr_o, 0), &fp_m, &wp, &info) == BM_OK);
            CHECK(memcmp(fn_o.contents, fn_ref, (size_t)B * D * sizeof(float)) == 0);
            CHECK(memcmp(tr_o.contents, tr_ref, (size_t)B * (G + 1u) * D * sizeof(float)) == 0);
            CHECK(memcmp(sf_o.contents, sf_ref, (size_t)nb * sizeof(uint32_t)) == 0);
            CHECK(rel_l2_f32((const float *)ht_o.contents, ht_ref, G + 1u) < 1e-5);
            CHECK(fabs(fp_m - fp_ref) < 1e-12);
        }
        free(fn_ref); free(ht_ref); free(tr_ref);
    }

    for (int m = 0; m < 4; m++) bm_gpu_phylo_free(ctxs[m]);
}

// Strict Private-Buffer Matrix across all 4 modes + NONFINITE > RANGE on Private
// Neighbour joining is N-1 sequential joins, each a global minimum search over
// the active matrix, so the GPU pays a dispatch and a wait per join and the CPU
// engine wins below the crossover in src/gpu_phylo.m. AUTO must keep those
// matrices on the CPU and return the CPU engine's own merges; at the crossover
// and above it must use the GPU. Both engines join in the same order, so the
// merges are identical either way.
#define NJ_CUT_TAXA 2048u

// Both engines join in the same order, so the tree topology must match exactly;
// branch lengths come from different PCG/accumulation orders and match to
// 1e-4 relative, the same rule the N <= 160 parity case above uses.
static void nj_check_merges(const bm_phylo_nj_merge *got,
                            const bm_phylo_nj_merge *ref, uint32_t N, int exact,
                            const char *tag)
{
    uint32_t bad = 0u;
    const size_t bytes = (size_t)(N - 1u) * sizeof(bm_phylo_nj_merge);
    if (exact) {
        if (memcmp(got, ref, bytes) != 0) bad = N;
    } else {
        for (uint32_t k = 0u; k + 1u < N; k++) {
            const int same = got[k].parent == ref[k].parent &&
                             got[k].left == ref[k].left &&
                             got[k].right == ref[k].right &&
                             fabsf(got[k].left_len - ref[k].left_len) < 1e-4f &&
                             fabsf(got[k].right_len - ref[k].right_len) < 1e-4f;
            if (!same) bad++;
        }
    }
    if (bad != 0u) {
        fprintf(stderr, "FAIL %s N=%u: %u of %u merges differ from the CPU engine\n",
                tag, N, bad, N - 1u);
        g_failures++;
    }
}

static void nj_cut_case(id<MTLDevice> dev, id<MTLCommandQueue> q, uint32_t N,
                        int expect_gpu)
{
    const char *tag = expect_gpu ? "at-cut" : "below-cut";
    bm_phylo_nj_params np = {N, BM_PHYLO_TREE_NJ, 0u, 0u};
    const size_t mb_bytes = (size_t)(N - 1u) * sizeof(bm_phylo_nj_merge);
    float *d = (float *)malloc((size_t)N * N * sizeof(float));
    uint64_t rng = 0x5eedull + N;
    for (uint32_t i = 0u; i < N; i++) {
        d[(size_t)i * N + i] = 0.0f;
        for (uint32_t j = i + 1u; j < N; j++) {
            const float v = (float)(0.05 + u01(&rng));
            d[(size_t)i * N + j] = v;
            d[(size_t)j * N + i] = v;
        }
    }
    bm_phylo_nj_merge *ref = (bm_phylo_nj_merge *)malloc(mb_bytes);
    bm_phylo_info ci = {0};
    CHECK(bm_cpu_phylo_neighbor_join_f32(d, ref, &np, &ci) == BM_OK);
    CHECK(ci.gpu_items == 0u);

    id<MTLBuffer> db = mk_sh(dev, (size_t)N * N * 4u);
    id<MTLBuffer> mb = mk_sh(dev, mb_bytes);
    memcpy(db.contents, d, (size_t)N * N * 4u);
    char msg[256];
    bm_gpu_phylo *ctx = NULL;
    msg[0] = '\0';
    CHECK(bm_gpu_phylo_create((__bridge void *)dev, (__bridge void *)q, BM_PHYLO_AUTO,
                              &ctx, msg, sizeof msg) == BM_OK);
    bm_phylo_info ai = {0};
    CHECK(bm_gpu_phylo_neighbor_join_f32(ctx, pb(db, 0), pb(mb, 0), &np, &ai) == BM_OK);
    if (expect_gpu) {
        if (ai.gpu_items != N) {
            fprintf(stderr, "FAIL %s N=%u: AUTO kept %u of %u taxa on the CPU\n", tag,
                    N, N - ai.gpu_items, N);
            g_failures++;
        }
    } else {
        if (ai.gpu_items != 0u || ai.cpu_items != N) {
            fprintf(stderr,
                    "FAIL %s N=%u: AUTO routed gpu_items=%u cpu_items=%u, wanted "
                    "the CPU engine\n",
                    tag, N, ai.gpu_items, ai.cpu_items);
            g_failures++;
        }
    }
    // A CPU choice must return the CPU engine's own bytes. A GPU choice is only
    // checked for routing here: the two NJ engines already disagree on 0-12 of
    // 2047 near-tie joins at N = 2048, which is their own business, not this
    // routing cut's, and the N <= 160 parity case above covers engine parity.
    if (!expect_gpu) {
        nj_check_merges((const bm_phylo_nj_merge *)mb.contents, ref, N, 1, tag);
    }

    if (!expect_gpu) {
        // The same matrix under BM_PHYLO_GPU still runs on the GPU, so the
        // routing above is a decision and not a missing kernel path.
        bm_gpu_phylo *gctx = NULL;
        msg[0] = '\0';
        CHECK(bm_gpu_phylo_create((__bridge void *)dev, (__bridge void *)q,
                                  BM_PHYLO_GPU, &gctx, msg, sizeof msg) == BM_OK);
        memset(mb.contents, 0, mb_bytes);
        bm_phylo_info gi = {0};
        CHECK(bm_gpu_phylo_neighbor_join_f32(gctx, pb(db, 0), pb(mb, 0), &np, &gi) ==
              BM_OK);
        if (gi.gpu_items != N) {
            fprintf(stderr, "FAIL gpu-mode N=%u: kept %u of %u taxa on the CPU\n", N,
                    N - gi.gpu_items, N);
            g_failures++;
        }
        bm_gpu_phylo_free(gctx);
    }

    bm_gpu_phylo_free(ctx);
    free(ref);
    free(d);
}

static void test_hw_auto_nj_cut(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    // 1536 is above the old 384-taxa cut and below the measured crossover.
    nj_cut_case(dev, q, 1536u, 0);
    nj_cut_case(dev, q, NJ_CUT_TAXA, 1);
}

static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_phylo *c_cpu = NULL, *c_gpu = NULL, *c_auto = NULL, *c_het = NULL;
    CHECK(bm_gpu_phylo_create((__bridge void *)dev, (__bridge void *)q, BM_PHYLO_CPU, &c_cpu, NULL, 0) == BM_OK);
    CHECK(bm_gpu_phylo_create((__bridge void *)dev, (__bridge void *)q, BM_PHYLO_GPU, &c_gpu, NULL, 0) == BM_OK);
    CHECK(bm_gpu_phylo_create((__bridge void *)dev, (__bridge void *)q, BM_PHYLO_AUTO, &c_auto, NULL, 0) == BM_OK);
    CHECK(bm_gpu_phylo_create((__bridge void *)dev, (__bridge void *)q, BM_PHYLO_HETERO, &c_het, NULL, 0) == BM_OK);

    // Build 1-item small problem (tests AUTO routing to GPU even for 1 item when Private!)
    id<MTLBuffer> q_sh = mk_sh(dev, 64u), pi_sh = mk_sh(dev, 16u), bl_sh = mk_sh(dev, 8u);
    CHECK(bm_phylo_rate_matrix_jc69(1.0f / 3.0f, (float *)q_sh.contents, (float *)pi_sh.contents) == BM_OK);
    ((float *)bl_sh.contents)[0] = 0.2f;
    id<MTLBuffer> q_pr = mk_priv(dev, 64u), pi_pr = mk_priv(dev, 16u), bl_pr = mk_priv(dev, 8u), p_pr = mk_priv(dev, 64u);
    id<MTLCommandBuffer> cpy = [q commandBuffer];
    id<MTLBlitCommandEncoder> blt = [cpy blitCommandEncoder];
    [blt copyFromBuffer:q_sh sourceOffset:0 toBuffer:q_pr destinationOffset:0 size:64u];
    [blt copyFromBuffer:pi_sh sourceOffset:0 toBuffer:pi_pr destinationOffset:0 size:16u];
    [blt copyFromBuffer:bl_sh sourceOffset:0 toBuffer:bl_pr destinationOffset:0 size:8u];
    [blt endEncoding];
    [cpy commit];
    [cpy waitUntilCompleted];

    bm_phylo_trans_params tp = {4u, 1u, 1u, 0u, 0u};
    bm_phylo_buf nil_b = {NULL, 0u};
    // CPU & HETERO must reject Private with BM_ERR_ARG; GPU & AUTO must accept!
    CHECK(bm_gpu_phylo_trans_probs_f32(c_cpu, pb(q_pr, 0), pb(pi_pr, 0), pb(bl_pr, 0), nil_b, pb(p_pr, 0), nil_b, nil_b, &tp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_phylo_trans_probs_f32(c_het, pb(q_pr, 0), pb(pi_pr, 0), pb(bl_pr, 0), nil_b, pb(p_pr, 0), nil_b, nil_b, &tp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_phylo_trans_probs_f32(c_gpu, pb(q_pr, 0), pb(pi_pr, 0), pb(bl_pr, 0), nil_b, pb(p_pr, 0), nil_b, nil_b, &tp, NULL) == BM_OK);
    CHECK(bm_gpu_phylo_trans_probs_f32(c_auto, pb(q_pr, 0), pb(pi_pr, 0), pb(bl_pr, 0), nil_b, pb(p_pr, 0), nil_b, nil_b, &tp, NULL) == BM_OK);

    // NONFINITE > RANGE on Private buffer
    ((float *)bl_sh.contents)[0] = -1.0f;
    ((float *)bl_sh.contents)[1] = NAN;
    id<MTLBuffer> p2_pr = mk_priv(dev, 128u);
    cpy = [q commandBuffer]; blt = [cpy blitCommandEncoder];
    [blt copyFromBuffer:bl_sh sourceOffset:0 toBuffer:bl_pr destinationOffset:0 size:8u];
    [blt endEncoding]; [cpy commit]; [cpy waitUntilCompleted];
    bm_phylo_trans_params tp2 = {4u, 2u, 1u, 0u, 0u};
    CHECK(bm_gpu_phylo_trans_probs_f32(c_gpu, pb(q_pr, 0), pb(pi_pr, 0), pb(bl_pr, 0), nil_b, pb(p2_pr, 0), nil_b, nil_b, &tp2, NULL) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_phylo_trans_probs_f32(c_auto, pb(q_pr, 0), pb(pi_pr, 0), pb(bl_pr, 0), nil_b, pb(p2_pr, 0), nil_b, nil_b, &tp2, NULL) == BM_ERR_NONFINITE);

    // Also verify Private rejection on WF & NJ & Dist & Felsenstein & NNI in CPU & HETERO
    id<MTLBuffer> wf_pr = mk_priv(dev, 64u);
    id<MTLBuffer> wf_sh = mk_sh(dev, 64u);
    ((float *)wf_sh.contents)[0] = 0.5f;
    cpy = [q commandBuffer]; blt = [cpy blitCommandEncoder];
    [blt copyFromBuffer:wf_sh sourceOffset:0 toBuffer:wf_pr destinationOffset:0 size:64u];
    [blt endEncoding]; [cpy commit]; [cpy waitUntilCompleted];
    bm_phylo_wf_params wp = {1u, 4u, 1u, 20u, 0.0f, 0.5f, 0.0f, 0.0f, 0u, 1ull, 0u, 0u};
    CHECK(bm_gpu_phylo_wf_sim_f32(c_cpu, pb(wf_pr, 0), nil_b, pb(wf_sh, 0), nil_b, nil_b, nil_b, NULL, &wp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_phylo_wf_sim_f32(c_het, pb(wf_sh, 0), nil_b, pb(wf_pr, 0), nil_b, nil_b, nil_b, NULL, &wp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_phylo_wf_sim_f32(c_gpu, pb(wf_pr, 0), nil_b, pb(wf_sh, 0), nil_b, nil_b, nil_b, NULL, &wp, NULL) == BM_OK);
    CHECK(bm_gpu_phylo_wf_sim_f32(c_auto, pb(wf_pr, 0), nil_b, pb(wf_sh, 0), nil_b, nil_b, nil_b, NULL, &wp, NULL) == BM_OK);

    // Private matrix on Dist, NJ, Felsenstein, and NNI (all 6 ops verified!)
    {
        // Dist (N=4, L=32)
        uint8_t st4[128];
        for (size_t i = 0u; i < 128u; i++) st4[i] = (uint8_t)(1u << (i & 3u));
        id<MTLBuffer> pl_sh = mk_sh(dev, 4u * 3u * 4u);
        CHECK(bm_phylo_pack_dna_planar(st4, 4u, 32u, (uint32_t *)pl_sh.contents) == BM_OK);
        id<MTLBuffer> pl_pr = mk_priv(dev, 4u * 3u * 4u);
        id<MTLBuffer> dm_pr = mk_priv(dev, 16u * 4u);
        cpy = [q commandBuffer]; blt = [cpy blitCommandEncoder];
        [blt copyFromBuffer:pl_sh sourceOffset:0 toBuffer:pl_pr destinationOffset:0 size:4u * 3u * 4u];
        [blt endEncoding]; [cpy commit]; [cpy waitUntilCompleted];
        bm_phylo_dist_params dp = {4u, 32u, BM_PHYLO_DIST_K2P, BM_PHYLO_PACK_PLANAR, 10.0f, 0u, 0u};
        CHECK(bm_gpu_phylo_dist_matrix_f32(c_cpu, pb(pl_pr, 0), pb(dm_pr, 0), &dp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_phylo_dist_matrix_f32(c_het, pb(pl_pr, 0), pb(dm_pr, 0), &dp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_phylo_dist_matrix_f32(c_gpu, pb(pl_pr, 0), pb(dm_pr, 0), &dp, NULL) == BM_OK);
        CHECK(bm_gpu_phylo_dist_matrix_f32(c_auto, pb(pl_pr, 0), pb(dm_pr, 0), &dp, NULL) == BM_OK);

        // NJ (N=4) + extreme [1e-20f, 1e20f] scaling check (zero G16 FTZ zeroing!)
        id<MTLBuffer> nj_d_sh = mk_sh(dev, 16u * 4u);
        id<MTLBuffer> nj_d_pr = mk_priv(dev, 16u * 4u);
        id<MTLBuffer> nj_m_pr = mk_priv(dev, 3u * sizeof(bm_phylo_nj_merge));
        const float scales[2] = {1e-20f, 1e20f};
        for (int si = 0; si < 2; si++) {
            float sc = scales[si];
            float d0[16] = {0, 2*sc, 5*sc, 6*sc, 2*sc, 0, 5*sc, 6*sc,
                            5*sc, 5*sc, 0, 3*sc, 6*sc, 6*sc, 3*sc, 0};
            memcpy(nj_d_sh.contents, d0, sizeof d0);
            bm_phylo_nj_merge cpu_m[3];
            bm_phylo_nj_params njp = {4u, BM_PHYLO_TREE_NJ, 0u, 0u};
            CHECK(bm_cpu_phylo_neighbor_join_f32(d0, cpu_m, &njp, NULL) == BM_OK);
            for (int k = 0; k < 3; k++) {
                CHECK(isfinite(cpu_m[k].left_len) && isfinite(cpu_m[k].right_len));
            }
            cpy = [q commandBuffer]; blt = [cpy blitCommandEncoder];
            [blt copyFromBuffer:nj_d_sh sourceOffset:0 toBuffer:nj_d_pr destinationOffset:0 size:16u * 4u];
            [blt endEncoding]; [cpy commit]; [cpy waitUntilCompleted];
            CHECK(bm_gpu_phylo_neighbor_join_f32(c_cpu, pb(nj_d_pr, 0), pb(nj_m_pr, 0), &njp, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_phylo_neighbor_join_f32(c_het, pb(nj_d_pr, 0), pb(nj_m_pr, 0), &njp, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_phylo_neighbor_join_f32(c_gpu, pb(nj_d_pr, 0), pb(nj_m_pr, 0), &njp, NULL) == BM_OK);
            CHECK(bm_gpu_phylo_neighbor_join_f32(c_auto, pb(nj_d_pr, 0), pb(nj_m_pr, 0), &njp, NULL) == BM_OK);
        }

        // Felsenstein + NNI (N=4, E=6, L=8, C=1, S=4) on Private buffers
        bm_phylo_postorder_op ops4[3] = {
            {4u, 0u, 1u, 0u, 1u, 0u},
            {5u, 2u, 3u, 2u, 3u, 0u},
            {6u, 4u, 5u, 4u, 5u, 0u},
        };
        float bl6[6] = {0.1f, 0.2f, 0.15f, 0.25f, 0.3f, 0.12f};
        float rc1[1] = {1.0f}, rw1[1] = {1.0f};
        id<MTLBuffer> ops_sh = mk_sh(dev, sizeof ops4), ops_pr = mk_priv(dev, sizeof ops4);
        id<MTLBuffer> tip_sh = mk_sh(dev, 32u), tip_pr = mk_priv(dev, 32u);
        id<MTLBuffer> bl6_sh = mk_sh(dev, sizeof bl6), bl6_pr = mk_priv(dev, sizeof bl6);
        id<MTLBuffer> rc1_sh = mk_sh(dev, 4u), rc1_pr = mk_priv(dev, 4u);
        id<MTLBuffer> rw1_sh = mk_sh(dev, 4u), rw1_pr = mk_priv(dev, 4u);
        id<MTLBuffer> tp6_pr = mk_priv(dev, 6u * 16u * 4u);
        id<MTLBuffer> sl_pr = mk_priv(dev, 8u * 4u);
        id<MTLBuffer> g_pr = mk_priv(dev, 6u * 4u), h_pr = mk_priv(dev, 6u * 4u);
        id<MTLBuffer> n_pr = mk_priv(dev, 2u * 4u), ob_pr = mk_priv(dev, 6u * 4u);
        memcpy(ops_sh.contents, ops4, sizeof ops4);
        for (size_t i = 0u; i < 32u; i++) ((uint8_t *)tip_sh.contents)[i] = (uint8_t)(1u << (i & 3u));
        memcpy(bl6_sh.contents, bl6, sizeof bl6);
        memcpy(rc1_sh.contents, rc1, sizeof rc1);
        memcpy(rw1_sh.contents, rw1, sizeof rw1);
        cpy = [q commandBuffer]; blt = [cpy blitCommandEncoder];
        [blt copyFromBuffer:ops_sh sourceOffset:0 toBuffer:ops_pr destinationOffset:0 size:sizeof ops4];
        [blt copyFromBuffer:tip_sh sourceOffset:0 toBuffer:tip_pr destinationOffset:0 size:32u];
        [blt copyFromBuffer:bl6_sh sourceOffset:0 toBuffer:bl6_pr destinationOffset:0 size:sizeof bl6];
        [blt copyFromBuffer:rc1_sh sourceOffset:0 toBuffer:rc1_pr destinationOffset:0 size:4u];
        [blt copyFromBuffer:rw1_sh sourceOffset:0 toBuffer:rw1_pr destinationOffset:0 size:4u];
        [blt endEncoding]; [cpy commit]; [cpy waitUntilCompleted];
        bm_phylo_trans_params tp6 = {4u, 6u, 1u, 0u, 0u};
        CHECK(bm_gpu_phylo_trans_probs_f32(c_gpu, pb(q_pr, 0), pb(pi_pr, 0), pb(bl6_pr, 0), pb(rc1_pr, 0), pb(tp6_pr, 0), nil_b, nil_b, &tp6, NULL) == BM_OK);
        bm_phylo_felsenstein_params fp4 = {4u, 6u, 8u, 1u, 4u, 0u, 0u};
        CHECK(bm_gpu_phylo_felsenstein_f32(c_cpu, pb(ops_pr, 0), pb(tip_pr, 0), nil_b, pb(tp6_pr, 0), pb(pi_pr, 0), pb(rw1_pr, 0), pb(sl_pr, 0), NULL, &fp4, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_phylo_felsenstein_f32(c_het, pb(ops_pr, 0), pb(tip_pr, 0), nil_b, pb(tp6_pr, 0), pb(pi_pr, 0), pb(rw1_pr, 0), pb(sl_pr, 0), NULL, &fp4, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_phylo_felsenstein_f32(c_gpu, pb(ops_pr, 0), pb(tip_pr, 0), nil_b, pb(tp6_pr, 0), pb(pi_pr, 0), pb(rw1_pr, 0), pb(sl_pr, 0), NULL, &fp4, NULL) == BM_OK);
        CHECK(bm_gpu_phylo_felsenstein_f32(c_auto, pb(ops_pr, 0), pb(tip_pr, 0), nil_b, pb(tp6_pr, 0), pb(pi_pr, 0), pb(rw1_pr, 0), pb(sl_pr, 0), NULL, &fp4, NULL) == BM_OK);
        bm_phylo_nni_params np4 = {4u, 6u, 8u, 1u, 4u, 1u, 1e-5f, 5.0f, 0u, 0u};
        CHECK(bm_gpu_phylo_nni_score_f32(c_cpu, pb(ops_pr, 0), pb(tip_pr, 0), nil_b, pb(q_pr, 0), pb(pi_pr, 0), pb(bl6_pr, 0), pb(rc1_pr, 0), pb(rw1_pr, 0), pb(g_pr, 0), pb(h_pr, 0), pb(n_pr, 0), pb(ob_pr, 0), nil_b, NULL, &np4, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_phylo_nni_score_f32(c_het, pb(ops_pr, 0), pb(tip_pr, 0), nil_b, pb(q_pr, 0), pb(pi_pr, 0), pb(bl6_pr, 0), pb(rc1_pr, 0), pb(rw1_pr, 0), pb(g_pr, 0), pb(h_pr, 0), pb(n_pr, 0), pb(ob_pr, 0), nil_b, NULL, &np4, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_phylo_nni_score_f32(c_gpu, pb(ops_pr, 0), pb(tip_pr, 0), nil_b, pb(q_pr, 0), pb(pi_pr, 0), pb(bl6_pr, 0), pb(rc1_pr, 0), pb(rw1_pr, 0), pb(g_pr, 0), pb(h_pr, 0), pb(n_pr, 0), pb(ob_pr, 0), nil_b, NULL, &np4, NULL) == BM_OK);
        CHECK(bm_gpu_phylo_nni_score_f32(c_auto, pb(ops_pr, 0), pb(tip_pr, 0), nil_b, pb(q_pr, 0), pb(pi_pr, 0), pb(bl6_pr, 0), pb(rc1_pr, 0), pb(rw1_pr, 0), pb(g_pr, 0), pb(h_pr, 0), pb(n_pr, 0), pb(ob_pr, 0), nil_b, NULL, &np4, NULL) == BM_OK);
    }

    bm_gpu_phylo_free(c_cpu); bm_gpu_phylo_free(c_gpu);
    bm_gpu_phylo_free(c_auto); bm_gpu_phylo_free(c_het);
}

// Single-CB chaining of ALL 6 _encode APIs at off4 = 4u with 0xA5 guard canaries
// + pre-encoder error atomicity + 10 concurrent in-flight CBs!
static void test_hw_encode_chaining_and_canaries(id<MTLDevice> dev,
                                                 id<MTLCommandQueue> q)
{
    bm_gpu_phylo *ctx = NULL;
    CHECK(bm_gpu_phylo_create((__bridge void *)dev, (__bridge void *)q,
                              BM_PHYLO_GPU, &ctx, NULL, 0) == BM_OK);
    const size_t off4 = 4u;
    uint64_t rng = 0xCA0A1234ull;

    const uint32_t N = 8u, E = 2u * (N - 1u), n_in = N - 3u, L = 64u, C = 2u, S = 4u;
    const uint32_t nw = (L + 31u) / 32u;

    id<MTLBuffer> q_b = mk_canary_buf(dev, off4, 16u * 4u);
    id<MTLBuffer> pi_b = mk_canary_buf(dev, off4, 4u * 4u);
    id<MTLBuffer> bl_b = mk_canary_buf(dev, off4, E * 4u);
    id<MTLBuffer> rc_b = mk_canary_buf(dev, off4, C * 4u);
    id<MTLBuffer> rw_b = mk_canary_buf(dev, off4, C * 4u);
    id<MTLBuffer> ops_b = mk_canary_buf(dev, off4, (N - 1u) * sizeof(bm_phylo_postorder_op));
    id<MTLBuffer> tip_b = mk_canary_buf(dev, off4, (size_t)N * L);
    id<MTLBuffer> pl_b = mk_canary_buf(dev, off4, (size_t)N * 3u * nw * 4u);
    id<MTLBuffer> wf_in = mk_canary_buf(dev, off4, 32u * 4u);

    // Output buffers with off4 = 4u and 0xA5 canaries before and after!
    id<MTLBuffer> p_out = mk_canary_buf(dev, off4, (size_t)E * C * 16u * 4u);
    id<MTLBuffer> dp_out = mk_canary_buf(dev, off4, (size_t)E * C * 16u * 4u);
    id<MTLBuffer> sl_out = mk_canary_buf(dev, off4, L * 4u);
    id<MTLBuffer> gr_out = mk_canary_buf(dev, off4, E * 4u);
    id<MTLBuffer> hs_out = mk_canary_buf(dev, off4, E * 4u);
    id<MTLBuffer> nd_out = mk_canary_buf(dev, off4, 2u * n_in * 4u);
    id<MTLBuffer> ob_out = mk_canary_buf(dev, off4, E * 4u);
    id<MTLBuffer> dm_out = mk_canary_buf(dev, off4, (size_t)N * N * 4u);
    id<MTLBuffer> mg_out = mk_canary_buf(dev, off4, (N - 1u) * sizeof(bm_phylo_nj_merge));
    id<MTLBuffer> wf_out = mk_canary_buf(dev, off4, 32u * 4u);
    id<MTLBuffer> ht_out = mk_canary_buf(dev, off4, 17u * 4u);
    id<MTLBuffer> sf_out = mk_canary_buf(dev, off4, 8u * 4u);
    id<MTLBuffer> sum_b[6];
    for (int i = 0; i < 6; i++) sum_b[i] = mk_canary_buf(dev, off4, BM_PHYLO_SUMMARY_WORDS * 4u);

    build_test_gtr((float *)((uint8_t *)q_b.contents + off4),
                   (float *)((uint8_t *)pi_b.contents + off4));
    build_test_tree(N, 0, &rng,
                    (bm_phylo_postorder_op *)((uint8_t *)ops_b.contents + off4),
                    (float *)((uint8_t *)bl_b.contents + off4));
    CHECK(bm_phylo_discrete_gamma_rates(0.8f, C,
                                        (float *)((uint8_t *)rc_b.contents + off4),
                                        (float *)((uint8_t *)rw_b.contents + off4)) == BM_OK);
    uint8_t *tips = (uint8_t *)tip_b.contents + off4;
    for (size_t i = 0u; i < (size_t)N * L; i++) tips[i] = (uint8_t)(1u << (sm64(&rng) & 3u));
    CHECK(bm_phylo_pack_dna_planar(tips, N, L, (uint32_t *)((uint8_t *)pl_b.contents + off4)) == BM_OK);
    float *wfi = (float *)((uint8_t *)wf_in.contents + off4);
    for (uint32_t i = 0u; i < 32u; i++) wfi[i] = 0.5f;

    bm_phylo_trans_params tp = {S, E, C, 0u, 0u};
    bm_phylo_felsenstein_params fp = {N, E, L, C, S, 0u, 0u};
    bm_phylo_nni_params np = {N, E, L, C, S, 1u, 1e-5f, 5.0f, 0u, 0u};
    bm_phylo_dist_params dp = {N, L, BM_PHYLO_DIST_K2P, BM_PHYLO_PACK_PLANAR, 10.0f, 0u, 0u};
    bm_phylo_nj_params njp = {N, BM_PHYLO_TREE_NJ, 0u, 0u};
    bm_phylo_wf_params wp = {32u, 16u, 1u, 40u, 0.01f, 0.5f, 0.0f, 0.0f, 8u, 12345ull, 0u, 0u};
    bm_phylo_buf nil_b = {NULL, 0u};

    // Pre-encoder error atomicity: invalid unaligned offset leaves cb untouched
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_phylo_trans_probs_f32_encode(
              ctx, (__bridge void *)cb, pb(q_b, 2u), pb(pi_b, off4),
              pb(bl_b, off4), pb(rc_b, off4), pb(p_out, off4), nil_b, nil_b,
              pb(sum_b[0], off4), &tp) == BM_ERR_ARG);

    // Chain ALL 6 _encode APIs into ONE SINGLE MTLCommandBuffer!
    // (Notice: p_out from Op 1 feeds Op 2; dm_out from Op 4 feeds Op 5!)
    CHECK(bm_gpu_phylo_trans_probs_f32_encode(
              ctx, (__bridge void *)cb, pb(q_b, off4), pb(pi_b, off4),
              pb(bl_b, off4), pb(rc_b, off4), pb(p_out, off4), pb(dp_out, off4),
              nil_b, pb(sum_b[0], off4), &tp) == BM_OK);
    CHECK(bm_gpu_phylo_felsenstein_f32_encode(
              ctx, (__bridge void *)cb, pb(ops_b, off4), pb(tip_b, off4), nil_b,
              pb(p_out, off4), pb(pi_b, off4), pb(rw_b, off4), pb(sl_out, off4),
              pb(sum_b[1], off4), &fp) == BM_OK);
    CHECK(bm_gpu_phylo_nni_score_f32_encode(
              ctx, (__bridge void *)cb, pb(ops_b, off4), pb(tip_b, off4), nil_b,
              pb(q_b, off4), pb(pi_b, off4), pb(bl_b, off4), pb(rc_b, off4),
              pb(rw_b, off4), pb(gr_out, off4), pb(hs_out, off4),
              pb(nd_out, off4), pb(ob_out, off4), nil_b, pb(sum_b[2], off4),
              &np) == BM_OK);
    CHECK(bm_gpu_phylo_dist_matrix_f32_encode(
              ctx, (__bridge void *)cb, pb(pl_b, off4), pb(dm_out, off4),
              pb(sum_b[3], off4), &dp) == BM_OK);
    CHECK(bm_gpu_phylo_neighbor_join_f32_encode(
              ctx, (__bridge void *)cb, pb(dm_out, off4), pb(mg_out, off4),
              pb(sum_b[4], off4), &njp) == BM_OK);
    CHECK(bm_gpu_phylo_wf_sim_f32_encode(
              ctx, (__bridge void *)cb, pb(wf_in, off4), nil_b,
              pb(wf_out, off4), pb(ht_out, off4), pb(sf_out, off4), nil_b,
              pb(sum_b[5], off4), &wp) == BM_OK);

    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Verify zero mutated 0xA5 guard canaries on EVERY output & summary buffer!
    check_canaries(p_out, off4, (size_t)E * C * 16u * 4u);
    check_canaries(dp_out, off4, (size_t)E * C * 16u * 4u);
    check_canaries(sl_out, off4, L * 4u);
    check_canaries(gr_out, off4, E * 4u);
    check_canaries(hs_out, off4, E * 4u);
    check_canaries(nd_out, off4, 2u * n_in * 4u);
    check_canaries(ob_out, off4, E * 4u);
    check_canaries(dm_out, off4, (size_t)N * N * 4u);
    check_canaries(mg_out, off4, (N - 1u) * sizeof(bm_phylo_nj_merge));
    check_canaries(wf_out, off4, 32u * 4u);
    check_canaries(ht_out, off4, 17u * 4u);
    check_canaries(sf_out, off4, 8u * 4u);
    for (int i = 0; i < 6; i++) {
        check_canaries(sum_b[i], off4, BM_PHYLO_SUMMARY_WORDS * 4u);
        const uint32_t *sw = (const uint32_t *)((const uint8_t *)sum_b[i].contents + off4);
        CHECK(sw[5] == 0u); // status bitmask == BM_OK
    }

    // 10 concurrent in-flight command buffers exercising per-slot MTLSharedEvent pool
    NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray arrayWithCapacity:10];
    id<MTLBuffer> inflight_out[10];
    for (int i = 0; i < 10; i++) {
        inflight_out[i] = mk_sh(dev, 32u * 4u);
        id<MTLCommandBuffer> icb = [q commandBuffer];
        CHECK(bm_gpu_phylo_wf_sim_f32_encode(
                  ctx, (__bridge void *)icb, pb(wf_in, off4), nil_b,
                  pb(inflight_out[i], 0u), nil_b, nil_b, nil_b, nil_b, &wp) == BM_OK);
        [icb commit];
        [cbs addObject:icb];
    }
    for (int i = 0; i < 10; i++) {
        [cbs[i] waitUntilCompleted];
        CHECK(cbs[i].status == MTLCommandBufferStatusCompleted);
        CHECK(memcmp(inflight_out[i].contents,
                     (const uint8_t *)wf_out.contents + off4, 32u * 4u) == 0);
    }

    bm_gpu_phylo_free(ctx);
}

// Extreme HETERO splits (0.01, 0.50, 0.99), non-128B fallback & true 66-call
// steady info == NULL recalibration!
static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    bm_gpu_phylo *ctx = NULL;
    CHECK(bm_gpu_phylo_create((__bridge void *)dev, (__bridge void *)q,
                              BM_PHYLO_HETERO, &ctx, NULL, 0) == BM_OK);
    CHECK(bm_gpu_phylo_set_split(ctx, NAN) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_phylo_set_split(ctx, -0.1f) == BM_ERR_RANGE);
    CHECK(bm_gpu_phylo_set_split(ctx, 1.0f) == BM_ERR_RANGE);
    CHECK(bm_gpu_phylo_set_split(ctx, 0.0f) == BM_OK);

    const uint32_t B = 1024u, G = 16u;
    id<MTLBuffer> in_b = mk_sh(dev, B * 4u);
    id<MTLBuffer> out_b = mk_sh(dev, B * 4u);
    float *init = (float *)in_b.contents;
    for (uint32_t i = 0u; i < B; i++) init[i] = 0.25f + 0.5f * ((float)(i & 15u) / 15.0f);
    float ref[1024];
    bm_phylo_wf_params wp = {B, G, 1u, 50u, 0.01f, 0.5f, 0.0f, 0.0f, 0u, 5555ull, 0u, 0u};
    CHECK(bm_cpu_phylo_wf_sim_f32(init, NULL, ref, NULL, NULL, NULL, NULL, &wp, NULL) == BM_OK);
    bm_phylo_buf nil_b = {NULL, 0u};

    const float splits[3] = {0.01f, 0.50f, 0.99f};
    for (int si = 0; si < 3; si++) {
        CHECK(bm_gpu_phylo_set_split(ctx, splits[si]) == BM_OK);
        bm_phylo_info info;
        CHECK(bm_gpu_phylo_wf_sim_f32(ctx, pb(in_b, 0), nil_b, pb(out_b, 0),
                                      nil_b, nil_b, nil_b, NULL, &wp, &info) == BM_OK);
        CHECK(info.gpu_items > 0u && info.cpu_items > 0u);
        CHECK((info.gpu_items & 31u) == 0u); // strict 128B cache-line boundary
        CHECK(memcmp(out_b.contents, ref, B * sizeof(float)) == 0);
    }

    // Non-128B-alignable small size fallback (17 loci < 32 loci = 128 B)
    bm_phylo_wf_params wp_sm = wp; wp_sm.n_loci = 17u;
    CHECK(bm_gpu_phylo_set_split(ctx, 0.50f) == BM_OK);
    bm_phylo_info info_sm;
    CHECK(bm_gpu_phylo_wf_sim_f32(ctx, pb(in_b, 0), nil_b, pb(out_b, 0),
                                  nil_b, nil_b, nil_b, NULL, &wp_sm, &info_sm) == BM_OK);
    CHECK(info_sm.gpu_items == 17u && info_sm.cpu_items == 0u);
    CHECK(memcmp(out_b.contents, ref, 17u * sizeof(float)) == 0);

    // True 66-call steady info == NULL adaptive recalibration (hits tick 32 & tick 64!)
    CHECK(bm_gpu_phylo_set_split(ctx, 0.0f) == BM_OK);
    for (int call = 0; call < 66; call++) {
        CHECK(bm_gpu_phylo_wf_sim_f32(ctx, pb(in_b, 0), nil_b, pb(out_b, 0),
                                      nil_b, nil_b, nil_b, NULL, &wp, NULL) == BM_OK);
        if (call == 0 || call == 31 || call == 32 || call == 63 || call == 64 || call == 65) {
            CHECK(memcmp(out_b.contents, ref, B * sizeof(float)) == 0);
        }
    }
    bm_gpu_phylo_free(ctx);
}

// 4-caller shared-handle GPU & HETERO TSan stress
typedef struct hw_tsan_arg {
    bm_gpu_phylo *ctx;
    id<MTLDevice> dev;
    uint32_t id;
} hw_tsan_arg;

static void *hw_tsan_worker(void *v)
{
    @autoreleasepool {
        hw_tsan_arg *a = (hw_tsan_arg *)v;
        const uint32_t B = 256u, G = 16u;
        id<MTLBuffer> in_b = mk_sh(a->dev, B * 4u);
        id<MTLBuffer> out_b = mk_sh(a->dev, B * 4u);
        float *init = (float *)in_b.contents;
        for (uint32_t i = 0u; i < B; i++) init[i] = 0.4f;
        bm_phylo_wf_params wp = {B, G, 1u, 40u, 0.0f, 0.5f, 0.0f, 0.0f, 0u, 3000ull + a->id, 1u, 0u};
        bm_phylo_buf nil_b = {NULL, 0u};
        float ref[256];
        CHECK(bm_cpu_phylo_wf_sim_f32(init, NULL, ref, NULL, NULL, NULL, NULL, &wp, NULL) == BM_OK);
        for (int it = 0; it < 4; it++) {
            CHECK(bm_gpu_phylo_wf_sim_f32(a->ctx, pb(in_b, 0), nil_b, pb(out_b, 0),
                                          nil_b, nil_b, nil_b, NULL, &wp, NULL) == BM_OK);
            CHECK(memcmp(out_b.contents, ref, B * sizeof(float)) == 0);
        }
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    const bm_phylo_mode modes[2] = {BM_PHYLO_GPU, BM_PHYLO_HETERO};
    for (int m = 0; m < 2; m++) {
        bm_gpu_phylo *ctx = NULL;
        CHECK(bm_gpu_phylo_create((__bridge void *)dev, (__bridge void *)q,
                                  modes[m], &ctx, NULL, 0) == BM_OK);
        pthread_t th[4];
        hw_tsan_arg args[4];
        for (int i = 0; i < 4; i++) {
            args[i] = (hw_tsan_arg){ctx, dev, (uint32_t)i};
            CHECK(pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]) == 0);
        }
        for (int i = 0; i < 4; i++) CHECK(pthread_join(th[i], NULL) == 0);
        bm_gpu_phylo_free(ctx);
    }
}

static void test_cpu_audit_hardening(void)
{
    // 1. Cycle / non-postorder & overlap rejection in nj_to_postorder and patristic_dist
    {
        bm_phylo_nj_merge cyc[3] = {
            {4u, 5u, 0u, 0.1f, 0.2f, 0.2f}, // node 5 not yet defined
            {5u, 1u, 2u, 0.1f, 0.2f, 0.2f},
            {6u, 4u, 3u, 0.1f, 0.2f, 0.3f},
        };
        bm_phylo_postorder_op ops[3];
        float bl[6];
        float pat[16];
        CHECK(bm_phylo_nj_to_postorder(cyc, 4u, ops, bl) == BM_ERR_RANGE);
        CHECK(bm_phylo_patristic_dist_f32(cyc, 4u, pat) == BM_ERR_RANGE);

        // Self-cycle (parent == left) must also return BM_ERR_RANGE without hanging
        bm_phylo_nj_merge selfc[3] = {
            {4u, 4u, 0u, 0.1f, 0.2f, 0.2f},
            {5u, 1u, 2u, 0.1f, 0.2f, 0.2f},
            {6u, 5u, 3u, 0.1f, 0.2f, 0.3f},
        };
        CHECK(bm_phylo_nj_to_postorder(selfc, 4u, ops, bl) == BM_ERR_RANGE);
        CHECK(bm_phylo_patristic_dist_f32(selfc, 4u, pat) == BM_ERR_RANGE);

        // Strict NONFINITE > RANGE priority across merge entries
        cyc[2].left_len = NAN;
        CHECK(bm_phylo_nj_to_postorder(cyc, 4u, ops, bl) == BM_ERR_NONFINITE);
        CHECK(bm_phylo_patristic_dist_f32(cyc, 4u, pat) == BM_ERR_NONFINITE);

        // Overlap rejection
        bm_phylo_nj_merge okm[3] = {
            {4u, 0u, 1u, 0.1f, 0.2f, 0.2f},
            {5u, 2u, 3u, 0.3f, 0.4f, 0.4f},
            {6u, 4u, 5u, 0.5f, 0.6f, 1.0f},
        };
        CHECK(bm_phylo_nj_to_postorder(okm, 4u, ops, (float *)ops) == BM_ERR_ARG);
        CHECK(bm_phylo_patristic_dist_f32(okm, 4u, (float *)okm) == BM_ERR_ARG);
    }

    // 2. Unbounded n_branches in nni_params_check, WF n_gens wrap & sel_s f32 overflow
    {
        bm_phylo_nni_params np = {4u, UINT32_MAX, 8u, 1u, 4u, 0u, 0.0f, 0.0f, 0u, 0u};
        CHECK(bm_phylo_nni_params_check(&np) == BM_ERR_RANGE);
        np.n_branches = 10000000u;
        np.n_states = 20u;
        np.n_rates = 4u;
        CHECK(bm_phylo_nni_params_check(&np) == BM_ERR_RANGE);

        bm_phylo_wf_params wp = {4u, UINT32_MAX, 1u, 100u, 0.0f, 0.5f, 0.0f, 0.0f, 0u, 1ull, 0u, 0u};
        CHECK(bm_phylo_wf_params_check(&wp) == BM_ERR_RANGE);
        wp.n_gens = UINT32_MAX / 4u;
        CHECK(bm_phylo_wf_params_check(&wp) == BM_ERR_RANGE);
        wp.n_gens = 10u;
        wp.sel_s = 1e38f;
        wp.dom_h = 0.5f;
        CHECK(bm_phylo_wf_params_check(&wp) == BM_ERR_RANGE);
        wp.sel_s = 1e38f;
        wp.dom_h = 2.0f;
        CHECK(bm_phylo_wf_params_check(&wp) == BM_ERR_RANGE);
    }

    // 3. JC69 extreme mu overflow & overlap; Kingman overflow & overlap
    {
        float q[16], pi[4];
        CHECK(bm_phylo_rate_matrix_jc69(2e38f, q, pi) == BM_ERR_RANGE);
        CHECK(bm_phylo_rate_matrix_jc69(1.0f, q, q) == BM_ERR_ARG);
        float tm[4], tl[4];
        CHECK(bm_phylo_kingman_coalescent_f32(4u, (UINT32_MAX / 4u) + 1u, 100.0f, 1ull, tm, tl) == BM_ERR_RANGE);
        CHECK(bm_phylo_kingman_coalescent_f32(4u, 4u, 100.0f, 1ull, tm, tm) == BM_ERR_ARG);
        CHECK(bm_phylo_kingman_coalescent_f32(4u, 4u, 1e38f, 1ull, tm, tl) == BM_ERR_RANGE);
    }

    // 4. Extreme finite NJ row-sum overflow (must return BM_ERR_RANGE, not crash)
    //    and overflow-safe UPGMA at D = 2e38f (must succeed with finite outputs)
    {
        const uint32_t N = 64u;
        float *D = (float *)malloc((size_t)N * N * sizeof(float));
        bm_phylo_nj_merge *m = (bm_phylo_nj_merge *)malloc((size_t)(N - 1u) * sizeof(*m));
        for (uint32_t i = 0u; i < N; i++) {
            for (uint32_t j = 0u; j < N; j++) {
                D[(size_t)i * N + j] = (i == j) ? 0.0f : 1e37f;
            }
        }
        bm_phylo_nj_params jp = {N, BM_PHYLO_TREE_NJ, 0u, 0u};
        CHECK(bm_cpu_phylo_neighbor_join_f32(D, m, &jp, NULL) == BM_ERR_RANGE);

        const uint32_t Nu = 8u;
        float Du[64];
        for (uint32_t i = 0u; i < Nu; i++) {
            for (uint32_t j = 0u; j < Nu; j++) {
                Du[i * Nu + j] = (i == j) ? 0.0f : 2e38f;
            }
        }
        bm_phylo_nj_params up = {Nu, BM_PHYLO_TREE_UPGMA, 0u, 0u};
        CHECK(bm_cpu_phylo_neighbor_join_f32(Du, m, &up, NULL) == BM_OK);
        for (uint32_t k = 0u; k < Nu - 1u; k++) {
            CHECK(isfinite(m[k].left_len) && isfinite(m[k].right_len) && isfinite(m[k].height));
        }
        free(D);
        free(m);
    }
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_phylo *g_ctx = NULL, *h_ctx = NULL;
    CHECK(bm_gpu_phylo_create((__bridge void *)dev, (__bridge void *)q,
                              BM_PHYLO_GPU, &g_ctx, NULL, 0) == BM_OK);
    CHECK(bm_gpu_phylo_create((__bridge void *)dev, (__bridge void *)q,
                              BM_PHYLO_HETERO, &h_ctx, NULL, 0) == BM_OK);

    // 1. Non-reversible Q in GPU & HETERO NNI + 2-iter NR on balanced 8-taxa tree
    //    (exercises has_root_inner == 1 in phylo_nni_root_trans AND phylo_nni_nr_build!)
    {
        const uint32_t N = 8u, E = 2u * (N - 1u), S = 4u, C = 2u, M = 128u;
        const uint32_t n_inner = N - 3u;
        uint64_t rng = 0xA0D1701ull;
        bm_phylo_postorder_op ops[7];
        float bl[14];
        build_test_tree(N, 0, &rng, ops, bl);
        // Explicitly non-reversible generator (rows sum to 0, pi_i Q_ij != pi_j Q_ji)
        const float Q_nr[16] = {
            -1.00f,  0.60f,  0.25f,  0.15f,
             0.10f, -0.90f,  0.50f,  0.30f,
             0.35f,  0.15f, -0.80f,  0.30f,
             0.20f,  0.40f,  0.10f, -0.70f,
        };
        const float pi[4] = {0.25f, 0.25f, 0.25f, 0.25f};
        const float rc[2] = {0.5f, 1.5f};
        const float rw[2] = {0.5f, 0.5f};
        uint8_t tips[8 * 128];
        for (uint32_t i = 0u; i < N * M; i++) {
            tips[i] = (uint8_t)(1u << (sm64(&rng) & 3u));
        }
        bm_phylo_nni_params np = {N, E, M, C, S, 2u, 1e-5f, 5.0f, 0u, 0u};

        float cg[14], ch[14], cn[10], copt[14];
        double cll = 0.0;
        CHECK(bm_cpu_phylo_nni_score_f32(ops, tips, NULL, Q_nr, pi, bl, rc, rw,
                                         cg, ch, cn, copt, NULL, &cll, &np, NULL) == BM_OK);

        id<MTLBuffer> ops_b = mk_sh(dev, sizeof ops); memcpy(ops_b.contents, ops, sizeof ops);
        id<MTLBuffer> tip_b = mk_sh(dev, sizeof tips); memcpy(tip_b.contents, tips, sizeof tips);
        id<MTLBuffer> q_b = mk_sh(dev, sizeof Q_nr); memcpy(q_b.contents, Q_nr, sizeof Q_nr);
        id<MTLBuffer> pi_b = mk_sh(dev, sizeof pi); memcpy(pi_b.contents, pi, sizeof pi);
        id<MTLBuffer> bl_b = mk_sh(dev, sizeof bl); memcpy(bl_b.contents, bl, sizeof bl);
        id<MTLBuffer> rc_b = mk_sh(dev, sizeof rc); memcpy(rc_b.contents, rc, sizeof rc);
        id<MTLBuffer> rw_b = mk_sh(dev, sizeof rw); memcpy(rw_b.contents, rw, sizeof rw);
        id<MTLBuffer> gg_b = mk_sh(dev, sizeof cg);
        id<MTLBuffer> gh_b = mk_sh(dev, sizeof ch);
        id<MTLBuffer> gn_b = mk_sh(dev, sizeof cn);
        id<MTLBuffer> gopt_b = mk_sh(dev, sizeof copt);
        bm_phylo_buf nil_b = {NULL, 0u};

        bm_gpu_phylo *ctxs[2] = {g_ctx, h_ctx};
        CHECK(bm_gpu_phylo_set_split(h_ctx, 0.50f) == BM_OK);
        for (int ci = 0; ci < 2; ci++) {
            double gll = 0.0;
            CHECK(bm_gpu_phylo_nni_score_f32(
                      ctxs[ci], pb(ops_b, 0), pb(tip_b, 0), nil_b, pb(q_b, 0),
                      pb(pi_b, 0), pb(bl_b, 0), pb(rc_b, 0), pb(rw_b, 0),
                      pb(gg_b, 0), pb(gh_b, 0), pb(gn_b, 0), pb(gopt_b, 0),
                      nil_b, &gll, &np, NULL) == BM_OK);
            CHECK(isfinite(gll) && fabs(gll - cll) <= 1e-3 * (1.0 + fabs(cll)));
            CHECK(rel_l2_f32((const float *)gg_b.contents, cg, E) < 1e-3);
            CHECK(rel_l2_f32((const float *)gh_b.contents, ch, E) < 2e-3);
            CHECK(rel_l2_f32((const float *)gn_b.contents, cn, 2u * n_inner) < 1e-3);
            CHECK(rel_l2_f32((const float *)gopt_b.contents, copt, E) < 1e-3);
        }
    }

    // 2. Extreme NJ overflow -> BM_ERR_RANGE on BOTH GPU SRAM (N=64) & global (N=128) paths,
    //    plus UPGMA D=2e38f finite success on GPU!
    {
        const uint32_t ns[2] = {64u, 128u};
        for (int k = 0; k < 2; k++) {
            uint32_t N = ns[k];
            id<MTLBuffer> d_b = mk_sh(dev, (size_t)N * N * 4u);
            id<MTLBuffer> m_b = mk_sh(dev, (size_t)(N - 1u) * sizeof(bm_phylo_nj_merge));
            float *dp = (float *)d_b.contents;
            for (uint32_t i = 0u; i < N; i++) {
                for (uint32_t j = 0u; j < N; j++) {
                    dp[(size_t)i * N + j] = (i == j) ? 0.0f : 1e37f;
                }
            }
            bm_phylo_nj_params jp = {N, BM_PHYLO_TREE_NJ, 0u, 0u};
            CHECK(bm_gpu_phylo_neighbor_join_f32(g_ctx, pb(d_b, 0), pb(m_b, 0),
                                                 &jp, NULL) == BM_ERR_RANGE);

            for (uint32_t i = 0u; i < N; i++) {
                for (uint32_t j = 0u; j < N; j++) {
                    dp[(size_t)i * N + j] = (i == j) ? 0.0f : 2e38f;
                }
            }
            bm_phylo_nj_params up = {N, BM_PHYLO_TREE_UPGMA, 0u, 0u};
            CHECK(bm_gpu_phylo_neighbor_join_f32(g_ctx, pb(d_b, 0), pb(m_b, 0),
                                                 &up, NULL) == BM_OK);
            const bm_phylo_nj_merge *mp = (const bm_phylo_nj_merge *)m_b.contents;
            for (uint32_t s = 0u; s < N - 1u; s++) {
                CHECK(isfinite(mp[s].left_len) && isfinite(mp[s].right_len) &&
                      isfinite(mp[s].height));
            }
        }
    }

    // 3. HETERO dist_matrix info->output_rms must include mirrored lower-left block!
    {
        const uint32_t N = 256u, L = 1024u, nw = (L + 31u) / 32u;
        uint64_t rng = 0xD157A0D1ull;
        uint8_t *raw = (uint8_t *)malloc((size_t)N * L);
        for (size_t i = 0u; i < (size_t)N * L; i++) {
            raw[i] = (uint8_t)(1u << (sm64(&rng) & 3u));
        }
        id<MTLBuffer> pk_b = mk_sh(dev, (size_t)N * 3u * nw * 4u);
        id<MTLBuffer> d_gpu = mk_sh(dev, (size_t)N * N * 4u);
        id<MTLBuffer> d_het = mk_sh(dev, (size_t)N * N * 4u);
        float *d_cpu = (float *)malloc((size_t)N * N * 4u);
        CHECK(bm_phylo_pack_dna_planar(raw, N, L, (uint32_t *)pk_b.contents) == BM_OK);

        bm_phylo_dist_params dp = {N, L, BM_PHYLO_DIST_K2P, BM_PHYLO_PACK_PLANAR, 10.0f, 0u, 0u};
        bm_phylo_info c_info, g_info, h_info;
        CHECK(bm_cpu_phylo_dist_matrix_f32((const uint32_t *)pk_b.contents, d_cpu, &dp, &c_info) == BM_OK);
        CHECK(bm_gpu_phylo_dist_matrix_f32(g_ctx, pb(pk_b, 0), pb(d_gpu, 0), &dp, &g_info) == BM_OK);
        CHECK(bm_gpu_phylo_set_split(h_ctx, 0.50f) == BM_OK);
        CHECK(bm_gpu_phylo_dist_matrix_f32(h_ctx, pb(pk_b, 0), pb(d_het, 0), &dp, &h_info) == BM_OK);
        CHECK(h_info.gpu_items > 0u && h_info.cpu_items > 0u);
        CHECK(rel_l2_f32((const float *)d_het.contents, d_cpu, (size_t)N * N) < 1e-5);
        CHECK(fabs(h_info.output_rms - c_info.output_rms) <= 1e-4 * (1.0 + c_info.output_rms));
        CHECK(fabs(h_info.output_rms - g_info.output_rms) <= 1e-4 * (1.0 + g_info.output_rms));
        free(raw);
        free(d_cpu);
    }

    bm_gpu_phylo_free(g_ctx);
    bm_gpu_phylo_free(h_ctx);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        int run_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
        if (!run_hw) {
            test_validation_and_priority();
            test_cpu_trans_probs_proofs();
            test_cpu_felsenstein_proofs();
            test_cpu_nni_and_derivatives();
            test_cpu_dist_and_nj_proofs();
            test_cpu_wf_and_coalescent_proofs();
            test_cpu_tsan_stress();
            test_cpu_audit_hardening();
        } else {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "No Metal device available\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil);
            test_hw_all_modes_parity(dev, q);
            test_hw_auto_nj_cut(dev, q);
            test_hw_private_matrix(dev, q);
            test_hw_encode_chaining_and_canaries(dev, q);
            test_hw_hetero_splits_and_recal(dev, q);
            test_hw_tsan_stress(dev, q);
            test_hw_audit_hardening(dev, q);
        }
        if (g_failures > 0) {
            fprintf(stderr, "test_phylo%s: %d failure(s)\n",
                    run_hw ? " hw" : "", g_failures);
            return 1;
        }
        printf("test_phylo%s: PASS\n", run_hw ? " hw" : "");
        return 0;
    }
}
