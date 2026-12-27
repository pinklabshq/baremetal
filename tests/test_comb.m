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

#include <baremetal/comb.h>

static _Atomic int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,     \
                    ##__VA_ARGS__);                                            \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

#define CHECK_OK(st, msg)                                                      \
    do {                                                                       \
        bm_status _s = (st);                                                   \
        if (_s != BM_OK) {                                                     \
            fprintf(stderr, "FAIL [%s:%d]: %s returned %d\n", __FILE__,        \
                    __LINE__, (msg), (int)_s);                                 \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// Deterministic PRNG and helpers
// ---------------------------------------------------------------------------

typedef struct rng64 {
    uint64_t s;
} rng64;

static uint64_t rng_u64(rng64 *r)
{
    uint64_t x = r->s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    r->s = x;
    return x * 2685821657736338717ull;
}

static double rng_u01(rng64 *r)
{
    return (double)(rng_u64(r) >> 11) * (1.0 / 9007199254740992.0);
}

static float rng_sym(rng64 *r) { return (float)(2.0 * rng_u01(r) - 1.0); }

static void fill_sym_ising(uint32_t n, float *J, float *h, float scale,
                           uint64_t seed)
{
    rng64 rng = {seed ^ 0x9E3779B97F4A7C15ull};
    for (uint32_t i = 0u; i < n; i++) {
        J[(size_t)i * n + i] = 0.0f;
        for (uint32_t j = i + 1u; j < n; j++) {
            float v = rng_sym(&rng) * scale;
            J[(size_t)i * n + j] = v;
            J[(size_t)j * n + i] = v;
        }
        if (h != NULL) h[i] = rng_sym(&rng) * (0.25f * scale);
    }
}

// ---------------------------------------------------------------------------
// Independent double-precision mathematical verifiers
// ---------------------------------------------------------------------------

static double exact_ising_energy_d(uint32_t n, const float *J, const float *h,
                                   const int8_t *s)
{
    double eq = 0.0, el = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        const double si = (double)s[i];
        double row = 0.0;
        const float *Ji = J + (size_t)i * n;
        for (uint32_t j = 0u; j < n; j++) {
            row += (double)Ji[j] * (double)s[j];
        }
        eq += si * row;
        if (h != NULL) el += (double)h[i] * si;
    }
    return -0.5 * eq - el;
}

static double brute_force_ising_ground(uint32_t n, const float *J,
                                       const float *h)
{
    const uint32_t lim = 1u << n;
    int8_t s[24];
    double best = INFINITY;
    for (uint32_t mask = 0u; mask < lim; mask++) {
        for (uint32_t i = 0u; i < n; i++) {
            s[i] = ((mask >> i) & 1u) ? (int8_t)1 : (int8_t)-1;
        }
        double e = exact_ising_energy_d(n, J, h, s);
        if (e < best) best = e;
    }
    return best;
}

static void audit_ising_outputs(uint32_t n, uint32_t R, const float *J,
                                const float *h, const int8_t *spins,
                                const float *energies, double rel_tol,
                                const char *tag)
{
    double max_scale = 0.0;
    for (size_t k = 0u; k < (size_t)n * n; k++) {
        double a = fabs((double)J[k]);
        if (a > max_scale) max_scale = a;
    }
    if (h != NULL) {
        for (uint32_t i = 0u; i < n; i++) {
            double a = fabs((double)h[i]);
            if (a > max_scale) max_scale = a;
        }
    }
    const double floor_e = max_scale * (double)n + 1e-37;
    for (uint32_t r = 0u; r < R; r++) {
        const int8_t *sr = spins + (size_t)r * n;
        for (uint32_t i = 0u; i < n; i++) {
            CHECK(sr[i] == (int8_t)-1 || sr[i] == (int8_t)1,
                  "%s spin[%u,%u]=%d not in {-1,+1}", tag, r, i, (int)sr[i]);
        }
        const double ex = exact_ising_energy_d(n, J, h, sr);
        const double got = (double)energies[r];
        CHECK(isfinite(got), "%s energy[%u] nonfinite", tag, r);
        const double denom = fmax(fabs(ex), floor_e);
        const double rel = fabs(got - ex) / denom;
        CHECK(rel <= rel_tol,
              "%s energy[%u] mismatch got=%.6e exact=%.6e rel=%.3e", tag, r,
              got, ex, rel);
    }
}

static double tsp_edge_d(const float *geom, uint32_t n, uint32_t kind,
                         uint32_t a, uint32_t b)
{
    if (kind == BM_COMB_TSP_COORDS_2D) {
        double dx = (double)geom[2u * a] - (double)geom[2u * b];
        double dy = (double)geom[2u * a + 1u] - (double)geom[2u * b + 1u];
        return hypot(dx, dy);
    } else if (kind == BM_COMB_TSP_COORDS_3D) {
        double dx = (double)geom[3u * a] - (double)geom[3u * b];
        double dy = (double)geom[3u * a + 1u] - (double)geom[3u * b + 1u];
        double dz = (double)geom[3u * a + 2u] - (double)geom[3u * b + 2u];
        return hypot(hypot(dx, dy), dz);
    } else {
        return (double)geom[(size_t)a * n + b];
    }
}

static double exact_tsp_length_d(const float *geom, uint32_t n, uint32_t kind,
                                 const uint32_t *tour)
{
    double sum = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        sum += tsp_edge_d(geom, n, kind, tour[i], tour[(i + 1u) % n]);
    }
    return sum;
}

static void audit_tsp_outputs(const bm_comb_tsp_desc *d, const float *geom,
                              const uint32_t *init_tours, const uint32_t *tours,
                              const float *lengths, const uint32_t *conv,
                              const char *tag)
{
    const uint32_t n = d->n, B = d->batch;
    const size_t g_one = (d->input_kind == BM_COMB_TSP_COORDS_2D)
                             ? (size_t)n * 2u
                             : ((d->input_kind == BM_COMB_TSP_COORDS_3D)
                                    ? (size_t)n * 3u
                                    : (size_t)n * n);
    const int bg = (d->flags & BM_COMB_TSP_FLAG_BATCHED_GEOM) != 0u;
    uint8_t *seen = (uint8_t *)malloc(n);
    for (uint32_t b = 0u; b < B; b++) {
        const float *gb = bg ? (geom + (size_t)b * g_one) : geom;
        const uint32_t *tb = tours + (size_t)b * n;
        memset(seen, 0, n);
        int valid = 1;
        for (uint32_t i = 0u; i < n; i++) {
            if (tb[i] >= n || seen[tb[i]] != 0u) {
                valid = 0;
                break;
            }
            seen[tb[i]] = 1u;
        }
        CHECK(valid, "%s batch %u tour is not a bijection", tag, b);
        if (!valid) continue;
        const double ex = exact_tsp_length_d(gb, n, d->input_kind, tb);
        const double got = (double)lengths[b];
        CHECK(isfinite(got), "%s batch %u length nonfinite", tag, b);
        const double rel = fabs(got - ex) / fmax(fabs(ex), 1e-37);
        CHECK(rel <= 1e-5, "%s batch %u len mismatch got=%.6e ex=%.6e rel=%.3e",
              tag, b, got, ex, rel);
        if (init_tours != NULL) {
            const double il = exact_tsp_length_d(
                gb, n, d->input_kind, init_tours + (size_t)b * n);
            CHECK(ex <= il * (1.0 + 1e-5) + 1e-37,
                  "%s batch %u non-monotonic out=%.6e > init=%.6e", tag, b, ex,
                  il);
        }
        if (conv != NULL && conv[b] != 0u && n <= 128u) {
            const double eps = 1e-4 * fmax(ex / (double)n, 1e-37);
            int has_imp = 0;
            for (uint32_t i = 0u; i + 2u < n && !has_imp; i++) {
                const uint32_t u0 = tb[i], u1 = tb[i + 1u];
                const double du = tsp_edge_d(gb, n, d->input_kind, u0, u1);
                const uint32_t j_end = (i == 0u) ? (n - 1u) : n;
                for (uint32_t j = i + 2u; j < j_end; j++) {
                    const uint32_t v0 = tb[j], v1 = tb[(j + 1u) % n];
                    const double old_c =
                        du + tsp_edge_d(gb, n, d->input_kind, v0, v1);
                    const double new_c =
                        tsp_edge_d(gb, n, d->input_kind, u0, v0) +
                        tsp_edge_d(gb, n, d->input_kind, u1, v1);
                    if (new_c + eps < old_c) {
                        has_imp = 1;
                        break;
                    }
                }
            }
            CHECK(!has_imp, "%s batch %u converged=1 but improving 2-opt exists",
                  tag, b);
        }
    }
    free(seen);
}

static void audit_lap_outputs(uint32_t n, uint32_t B, const float *cost,
                              const uint32_t *assign, const float *u_out,
                              const float *v_out, const float *total_out,
                              double dual_tol, const char *tag)
{
    uint8_t *seen = (uint8_t *)malloc(n);
    for (uint32_t b = 0u; b < B; b++) {
        const float *C = cost + (size_t)b * n * n;
        const uint32_t *pi = assign + (size_t)b * n;
        memset(seen, 0, n);
        int valid = 1;
        for (uint32_t i = 0u; i < n; i++) {
            if (pi[i] >= n || seen[pi[i]] != 0u) {
                valid = 0;
                break;
            }
            seen[pi[i]] = 1u;
        }
        CHECK(valid, "%s batch %u assign not a bijection", tag, b);
        if (!valid) continue;

        double max_c = 0.0;
        for (size_t k = 0u; k < (size_t)n * n; k++) {
            double a = fabs((double)C[k]);
            if (a > max_c) max_c = a;
        }
        double primal = 0.0, abs_sum = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            double cij = (double)C[(size_t)i * n + pi[i]];
            primal += cij;
            abs_sum += fabs(cij);
        }
        const double got = (double)total_out[b];
        CHECK(isfinite(got), "%s batch %u total_cost nonfinite", tag, b);
        const double p_den = fmax(abs_sum, fmax(max_c, 1e-37));
        CHECK(fabs(got - primal) <= 1e-4 * p_den,
              "%s batch %u total mismatch got=%.6e primal=%.6e", tag, b, got,
              primal);

        if (u_out != NULL && v_out != NULL) {
            const float *u = u_out + (size_t)b * n;
            const float *v = v_out + (size_t)b * n;
            double dual = 0.0;
            double max_viol = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                CHECK(isfinite(u[i]) && isfinite(v[i]),
                      "%s batch %u nonfinite dual", tag, b);
                dual += (double)u[i] + (double)v[i];
                for (uint32_t j = 0u; j < n; j++) {
                    double viol = ((double)u[i] + (double)v[j]) -
                                  (double)C[(size_t)i * n + j];
                    if (viol > max_viol) max_viol = viol;
                }
            }
            const double feas_lim = dual_tol * fmax(max_c, 1e-37);
            CHECK(max_viol <= feas_lim,
                  "%s batch %u dual infeasible max_viol=%.3e lim=%.3e", tag, b,
                  max_viol, feas_lim);
            const double gap_lim = dual_tol * (double)n * fmax(max_c, 1e-37);
            CHECK(fabs(primal - dual) <= gap_lim,
                  "%s batch %u duality gap=%.3e lim=%.3e (primal=%.6e dual=%.6e)",
                  tag, b, fabs(primal - dual), gap_lim, primal, dual);
        }
    }
    free(seen);
}

static void audit_sat_outputs(uint32_t n_vars, uint32_t n_clauses,
                              uint32_t replicas, const uint32_t *c_ptr,
                              const int32_t *c_lits, const uint8_t *assign,
                              const uint32_t *unsat_out, const char *tag)
{
    for (uint32_t r = 0u; r < replicas; r++) {
        const uint8_t *a = assign + (size_t)r * n_vars;
        for (uint32_t v = 0u; v < n_vars; v++) {
            CHECK(a[v] == 0u || a[v] == 1u, "%s r=%u var %u val=%u", tag, r, v,
                  (unsigned)a[v]);
        }
        uint32_t exact_u = 0u;
        for (uint32_t c = 0u; c < n_clauses; c++) {
            int sat = 0;
            for (uint32_t k = c_ptr[c]; k < c_ptr[c + 1u]; k++) {
                int32_t lit = c_lits[k];
                uint32_t v = (uint32_t)(lit > 0 ? lit - 1 : -lit - 1);
                if ((lit > 0 && a[v] != 0u) || (lit < 0 && a[v] == 0u)) {
                    sat = 1;
                    break;
                }
            }
            if (!sat) exact_u++;
        }
        CHECK(unsat_out[r] == exact_u, "%s r=%u unsat=%u exact=%u", tag, r,
              unsat_out[r], exact_u);
    }
}

// Independent pure-double Edmonds-Karp reference for Max-Flow verification.
static double edmonds_karp_ref(uint32_t V, uint32_t E, uint32_t s, uint32_t t,
                               const uint32_t *rp, const uint32_t *ci,
                               const float *cap)
{
    if (E == 0u) return 0.0;
    double max_c = 0.0;
    for (uint32_t e = 0u; e < E; e++) {
        if ((double)cap[e] > max_c) max_c = (double)cap[e];
    }
    if (max_c == 0.0) return 0.0;
    int se = 0;
    (void)frexp(max_c, &se);

    typedef struct ek_arc {
        uint32_t to;
        uint32_t rev;
        double cap;
    } ek_arc;
    uint32_t *deg = (uint32_t *)calloc(V, sizeof(uint32_t));
    for (uint32_t u = 0u; u < V; u++) {
        for (uint32_t e = rp[u]; e < rp[u + 1u]; e++) {
            uint32_t v = ci[e];
            if (u == v) continue;
            deg[u]++;
            deg[v]++;
        }
    }
    uint32_t *head = (uint32_t *)malloc(((size_t)V + 1u) * sizeof(uint32_t));
    uint32_t *cur = (uint32_t *)malloc((size_t)V * sizeof(uint32_t));
    head[0] = 0u;
    for (uint32_t u = 0u; u < V; u++) {
        head[u + 1u] = head[u] + deg[u];
        cur[u] = head[u];
    }
    ek_arc *arcs = (ek_arc *)malloc(((size_t)head[V] + 1u) * sizeof(ek_arc));
    for (uint32_t u = 0u; u < V; u++) {
        for (uint32_t e = rp[u]; e < rp[u + 1u]; e++) {
            uint32_t v = ci[e];
            if (u == v) continue;
            uint32_t fa = cur[u]++, ra = cur[v]++;
            arcs[fa] = (ek_arc){v, ra, ldexp((double)cap[e], -se)};
            arcs[ra] = (ek_arc){u, fa, 0.0};
        }
    }

    uint32_t *q = (uint32_t *)malloc(V * sizeof(uint32_t));
    int32_t *par_v = (int32_t *)malloc(V * sizeof(int32_t));
    uint32_t *par_a = (uint32_t *)malloc(V * sizeof(uint32_t));
    double flow = 0.0;
    for (;;) {
        for (uint32_t u = 0u; u < V; u++) par_v[u] = -1;
        par_v[s] = (int32_t)s;
        uint32_t qh = 0u, qt = 0u;
        q[qt++] = s;
        while (qh < qt && par_v[t] == -1) {
            uint32_t u = q[qh++];
            for (uint32_t a = head[u]; a < head[u + 1u]; a++) {
                if (arcs[a].cap > 1e-13 && par_v[arcs[a].to] == -1) {
                    par_v[arcs[a].to] = (int32_t)u;
                    par_a[arcs[a].to] = a;
                    q[qt++] = arcs[a].to;
                }
            }
        }
        if (par_v[t] == -1) break;
        double push = INFINITY;
        for (uint32_t v = t; v != s; v = (uint32_t)par_v[v]) {
            if (arcs[par_a[v]].cap < push) push = arcs[par_a[v]].cap;
        }
        for (uint32_t v = t; v != s; v = (uint32_t)par_v[v]) {
            uint32_t a = par_a[v];
            arcs[a].cap -= push;
            arcs[arcs[a].rev].cap += push;
        }
        flow += push;
    }

    free(deg);
    free(head);
    free(cur);
    free(arcs);
    free(q);
    free(par_v);
    free(par_a);
    return ldexp(flow, se);
}

static void audit_maxflow_outputs(const bm_comb_maxflow_desc *d,
                                  const uint32_t *rp, const uint32_t *ci,
                                  const float *cap, const float *flow,
                                  const float *mf, const uint8_t *cut,
                                  int check_ek, const char *tag)
{
    const uint32_t V = d->n_verts, E = d->n_edges, B = d->batch;
    const uint32_t s = d->source, t = d->sink;
    double *net = (double *)malloc(V * sizeof(double));
    for (uint32_t b = 0u; b < B; b++) {
        const float *cb = E > 0u ? (cap + (size_t)b * E) : NULL;
        const float *fb = E > 0u ? (flow + (size_t)b * E) : NULL;
        const uint8_t *cmb = cut != NULL ? (cut + (size_t)b * V) : NULL;
        double max_c = 0.0;
        for (uint32_t e = 0u; e < E; e++) {
            if ((double)cb[e] > max_c) max_c = (double)cb[e];
        }
        const double scale_ref = fmax(fmax((double)mf[b], max_c), 1e-37);
        CHECK(isfinite(mf[b]) && mf[b] >= 0.0f, "%s b=%u invalid mf=%.3e", tag,
              b, (double)mf[b]);

        memset(net, 0, V * sizeof(double));
        for (uint32_t u = 0u; u < V; u++) {
            for (uint32_t e = rp[u]; e < rp[u + 1u]; e++) {
                const uint32_t v = ci[e];
                const double f = (double)fb[e];
                const double c = (double)cb[e];
                CHECK(isfinite(f), "%s b=%u e=%u nonfinite flow", tag, b, e);
                CHECK(f >= -1e-6 * scale_ref && f <= c + 1e-5 * scale_ref,
                      "%s b=%u e=%u flow=%.6e out of [0, %.6e]", tag, b, e, f,
                      c);
                net[u] += f;
                net[v] -= f;
            }
        }
        for (uint32_t u = 0u; u < V; u++) {
            if (u == s || u == t) continue;
            CHECK(fabs(net[u]) <= 1e-4 * scale_ref,
                  "%s b=%u vertex %u conservation viol=%.3e scale=%.3e", tag, b,
                  u, fabs(net[u]), scale_ref);
        }
        CHECK(fabs(net[s] - (double)mf[b]) <= 1e-4 * scale_ref,
              "%s b=%u source outflow=%.6e != mf=%.6e", tag, b, net[s],
              (double)mf[b]);
        CHECK(fabs((-net[t]) - (double)mf[b]) <= 1e-4 * scale_ref,
              "%s b=%u sink inflow=%.6e != mf=%.6e", tag, b, -net[t],
              (double)mf[b]);

        if (cmb != NULL) {
            for (uint32_t u = 0u; u < V; u++) {
                CHECK(cmb[u] == 0u || cmb[u] == 1u, "%s b=%u cut[%u]=%u", tag,
                      b, u, (unsigned)cmb[u]);
            }
            CHECK(cmb[s] == 1u && cmb[t] == 0u, "%s b=%u cut[s]=%u cut[t]=%u",
                  tag, b, (unsigned)cmb[s], (unsigned)cmb[t]);
            double cut_cap = 0.0;
            for (uint32_t u = 0u; u < V; u++) {
                if (cmb[u] == 0u) continue;
                for (uint32_t e = rp[u]; e < rp[u + 1u]; e++) {
                    if (cmb[ci[e]] == 0u) cut_cap += (double)cb[e];
                }
            }
            CHECK(fabs(cut_cap - (double)mf[b]) <= 1e-4 * scale_ref,
                  "%s b=%u min-cut=%.6e != max-flow=%.6e", tag, b, cut_cap,
                  (double)mf[b]);
        }

        if (check_ek) {
            const double ek = edmonds_karp_ref(V, E, s, t, rp, ci, cb);
            CHECK(fabs((double)mf[b] - ek) <= 1e-4 * fmax(ek, scale_ref),
                  "%s b=%u mf=%.6e != Edmonds-Karp=%.6e", tag, b, (double)mf[b],
                  ek);
        }
    }
    free(net);
}

// ---------------------------------------------------------------------------
// Graph and SAT generators
// ---------------------------------------------------------------------------

typedef struct csr_graph {
    uint32_t V;
    uint32_t E;
    uint32_t *rp;
    uint32_t *ci;
    float *cap;
} csr_graph;

static void free_graph(csr_graph *g)
{
    free(g->rp);
    free(g->ci);
    free(g->cap);
    memset(g, 0, sizeof *g);
}

// The vs-case cut network: node 0 feeds half the grid, the other half feeds
// node V-1, and the interior is a grid with matching weights.
static csr_graph make_cut_grid(uint32_t V, uint64_t seed)
{
    const uint32_t M = V - 2u;
    uint32_t W = (uint32_t)sqrt((double)M);
    if (W < 2u) W = 2u;
    const uint32_t H = (M + W - 1u) / W;
    const uint32_t max_e = M * 5u + 16u;
    uint32_t *rp = (uint32_t *)calloc((size_t)V + 1u, sizeof(uint32_t));
    uint32_t *ci = (uint32_t *)malloc((size_t)max_e * sizeof(uint32_t));
    float *cap = (float *)malloc((size_t)max_e * sizeof(float));
    rng64 rng = {seed ^ 0x158CAFEBABE12345ull};
    uint32_t e = 0u;
    for (uint32_t idx = 0u; idx < M; idx++) {
        const uint32_t r = idx / W, c = idx % W;
        if (c < W / 2u && ((r + c) & 1u) == 0u) {
            ci[e] = idx + 1u;
            cap[e++] = 1.0f + 3.0f * (float)rng_u01(&rng);
        }
    }
    for (uint32_t idx = 0u; idx < M; idx++) {
        const uint32_t u = idx + 1u;
        const uint32_t r = idx / W, c = idx % W;
        rp[u] = e;
        if (c + 1u < W && idx + 1u < M) {
            ci[e] = u + 1u;
            cap[e++] = 0.2f + (float)rng_u01(&rng);
        }
        if (c > 0u) {
            ci[e] = u - 1u;
            cap[e++] = 0.2f + (float)rng_u01(&rng);
        }
        if (r + 1u < H && idx + W < M) {
            ci[e] = u + W;
            cap[e++] = 0.2f + (float)rng_u01(&rng);
        }
        if (r > 0u) {
            ci[e] = u - W;
            cap[e++] = 0.2f + (float)rng_u01(&rng);
        }
        if (c >= W / 2u && ((r + c) & 1u) == 1u) {
            ci[e] = V - 1u;
            cap[e++] = 1.0f + 3.0f * (float)rng_u01(&rng);
        }
    }
    rp[V - 1u] = e;
    rp[V] = e;
    return (csr_graph){V, e, rp, ci, cap};
}

static csr_graph make_grid_graph(uint32_t rows, uint32_t cols, float scale,
                                 uint64_t seed)
{
    const uint32_t V = rows * cols;
    const uint32_t max_e = 4u * V;
    uint32_t *rp = (uint32_t *)calloc(V + 1u, sizeof(uint32_t));
    uint32_t *ci = (uint32_t *)malloc(max_e * sizeof(uint32_t));
    float *cap = (float *)malloc(max_e * sizeof(float));
    rng64 rng = {seed ^ 0x517CC1B727220A95ull};
    uint32_t e = 0u;
    for (uint32_t r = 0u; r < rows; r++) {
        for (uint32_t c = 0u; c < cols; c++) {
            uint32_t u = r * cols + c;
            rp[u] = e;
            if (c + 1u < cols) {
                ci[e] = u + 1u;
                cap[e++] = (0.1f + (float)rng_u01(&rng)) * scale;
            }
            if (r + 1u < rows) {
                ci[e] = u + cols;
                cap[e++] = (0.1f + (float)rng_u01(&rng)) * scale;
            }
            if (c > 0u) {
                ci[e] = u - 1u;
                cap[e++] = (0.05f + 0.5f * (float)rng_u01(&rng)) * scale;
            }
            if (r > 0u) {
                ci[e] = u - cols;
                cap[e++] = (0.05f + 0.5f * (float)rng_u01(&rng)) * scale;
            }
        }
    }
    rp[V] = e;
    return (csr_graph){V, e, rp, ci, cap};
}

// 8-connected cut grid with checkerboard terminal arcs: arcs stay next to
// their source vertex and E ~ 8V, the shape a graph cut on an image takes.
static csr_graph make_mesh8_graph(uint32_t side, uint64_t seed)
{
    const uint32_t M = side * side;
    const uint32_t V = M + 2u;
    const uint32_t max_e = 10u * V;
    uint32_t *rp = (uint32_t *)calloc(V + 1u, sizeof(uint32_t));
    uint32_t *ci = (uint32_t *)malloc(max_e * sizeof(uint32_t));
    float *cap = (float *)malloc(max_e * sizeof(float));
    rng64 rng = {seed ^ 0x0C7A9D11ull};
    uint32_t e = 0u;
    rp[0] = e;
    for (uint32_t idx = 0u; idx < M; idx++) {
        if (idx % side < side / 2u &&
            (((idx / side) + (idx % side)) & 1u) == 0u) {
            ci[e] = idx + 1u;
            cap[e++] = 0.2f + 1.2f * (float)rng_u01(&rng);
        }
    }
    rp[1] = e;
    for (uint32_t idx = 0u; idx < M; idx++) {
        const uint32_t u = idx + 1u;
        const int32_t r = (int32_t)(idx / side), c = (int32_t)(idx % side);
        rp[u] = e;
        for (int32_t dr = -1; dr <= 1; dr++) {
            for (int32_t dc = -1; dc <= 1; dc++) {
                if (dr == 0 && dc == 0) continue;
                const int32_t rr = r + dr, cc = c + dc;
                if (rr < 0 || rr >= (int32_t)side || cc < 0 ||
                    cc >= (int32_t)side) {
                    continue;
                }
                ci[e] = (uint32_t)rr * side + (uint32_t)cc + 1u;
                cap[e++] = 0.2f + 1.2f * (float)rng_u01(&rng);
            }
        }
        if (r + 1 == (int32_t)side) {
            ci[e] = V - 1u;
            cap[e++] = 0.2f + 1.2f * (float)rng_u01(&rng);
        }
    }
    rp[V - 1u] = e;
    rp[V] = e;
    return (csr_graph){V, e, rp, ci, cap};
}

static void make_planted_3sat(uint32_t n_vars, uint32_t n_clauses,
                              uint64_t seed, uint32_t *c_ptr, int32_t *c_lits)
{
    rng64 rng = {seed ^ 0xD1B54A32D192ED03ull};
    uint8_t *sol = (uint8_t *)malloc(n_vars);
    for (uint32_t v = 0u; v < n_vars; v++) sol[v] = (uint8_t)(rng_u64(&rng) & 1u);
    uint32_t p = 0u;
    for (uint32_t c = 0u; c < n_clauses; c++) {
        c_ptr[c] = p;
        uint32_t vs[3];
        vs[0] = (uint32_t)(rng_u64(&rng) % n_vars);
        do { vs[1] = (uint32_t)(rng_u64(&rng) % n_vars); } while (vs[1] == vs[0]);
        do { vs[2] = (uint32_t)(rng_u64(&rng) % n_vars); } while (vs[2] == vs[0] || vs[2] == vs[1]);
        int32_t lits[3];
        int sat = 0;
        for (uint32_t k = 0u; k < 3u; k++) {
            int pos = (int)(rng_u64(&rng) & 1u);
            lits[k] = pos ? (int32_t)(vs[k] + 1u) : -(int32_t)(vs[k] + 1u);
            if ((pos && sol[vs[k]]) || (!pos && !sol[vs[k]])) sat = 1;
        }
        if (!sat) lits[0] = -lits[0];
        c_lits[p++] = lits[0];
        c_lits[p++] = lits[1];
        c_lits[p++] = lits[2];
    }
    c_ptr[n_clauses] = p;
    free(sol);
}

// ---------------------------------------------------------------------------
// 1. Descriptor validation, overlap rejection, and NONFINITE > RANGE priority
// ---------------------------------------------------------------------------

static void test_cpu_validation_and_priority(void)
{
    CHECK(bm_comb_params_check(NULL) == BM_OK, "NULL params OK");
    bm_comb_params bad_p = {.threads = 0u, .flags = 1u};
    CHECK(bm_comb_params_check(&bad_p) == BM_ERR_RANGE, "nonzero params.flags");
    bm_comb_params hi_t = {.threads = BM_COMB_MAX_THREADS + 1u, .flags = 0u};
    CHECK(bm_comb_params_check(&hi_t) == BM_ERR_RANGE, "threads > max");

    bm_comb_sb_desc sb = {0};
    CHECK(bm_comb_sb_desc_check(NULL) == BM_ERR_ARG, "sb NULL");
    CHECK(bm_comb_sb_desc_check(&sb) == BM_ERR_RANGE, "sb 0");
    sb = (bm_comb_sb_desc){.n = 8u, .replicas = 4u, .steps = 10u,
                           .variant = BM_COMB_SB_BALLISTIC, .dt = 0.5f,
                           .a0 = 1.0f, .c0 = 0.0f, .seed = 1ull};
    CHECK(bm_comb_sb_desc_check(&sb) == BM_OK, "sb valid");
    sb.dt = -1.0f;
    CHECK(bm_comb_sb_desc_check(&sb) == BM_ERR_RANGE, "sb dt < 0");
    sb.dt = NAN;
    CHECK(bm_comb_sb_desc_check(&sb) == BM_ERR_NONFINITE, "sb dt NAN");
    sb.dt = 0.5f;
    sb.variant = 99u;
    CHECK(bm_comb_sb_desc_check(&sb) == BM_ERR_RANGE, "sb bad variant");

    bm_comb_pt_desc pt = {.n = 8u, .replicas = 4u, .sweeps = 10u,
                          .swap_interval = 2u, .beta_min = 0.1f,
                          .beta_max = 2.0f, .seed = 1ull};
    CHECK(bm_comb_pt_desc_check(&pt) == BM_OK, "pt valid");
    pt.beta_min = 3.0f;
    CHECK(bm_comb_pt_desc_check(&pt) == BM_ERR_RANGE, "pt beta_min > beta_max");

    bm_comb_tsp_desc tsp = {.n = 8u, .batch = 2u, .max_iters = 50u,
                            .input_kind = BM_COMB_TSP_COORDS_2D,
                            .flags = BM_COMB_TSP_FLAG_FIRST_IMP};
    CHECK(bm_comb_tsp_desc_check(&tsp) == BM_OK, "tsp valid");
    tsp.n = 2u;
    CHECK(bm_comb_tsp_desc_check(&tsp) == BM_ERR_RANGE, "tsp n < 3");

    bm_comb_lap_desc lap = {.n = 8u, .batch = 2u};
    CHECK(bm_comb_lap_desc_check(&lap) == BM_OK, "lap valid");
    lap.n = 0u;
    CHECK(bm_comb_lap_desc_check(&lap) == BM_ERR_RANGE, "lap n == 0");

    bm_comb_sat_desc sat = {.n_vars = 8u, .n_clauses = 4u, .nnz = 12u,
                            .replicas = 2u, .max_flips = 100u,
                            .mode = BM_COMB_SAT_PROBSAT_POLY};
    CHECK(bm_comb_sat_desc_check(&sat) == BM_OK, "sat valid");
    sat.mode = 7u;
    CHECK(bm_comb_sat_desc_check(&sat) == BM_ERR_RANGE, "sat bad mode");

    bm_comb_maxflow_desc mf = {.n_verts = 4u, .n_edges = 3u, .batch = 1u,
                               .source = 0u, .sink = 3u};
    CHECK(bm_comb_maxflow_desc_check(&mf) == BM_OK, "mf valid");
    mf.sink = 0u;
    CHECK(bm_comb_maxflow_desc_check(&mf) == BM_ERR_RANGE, "mf s == t");
    mf.sink = 4u;
    CHECK(bm_comb_maxflow_desc_check(&mf) == BM_ERR_RANGE, "mf sink >= V");

    // NONFINITE > RANGE priority on PT, TSP, MaxFlow + SB/LAP NONFINITE + SAT RANGE
    {
        float J[64] = {0};
        J[1] = NAN;
        int8_t bad_init[32];
        memset(bad_init, 5, sizeof bad_init);
        int8_t sp[32];
        float en[4];
        bm_comb_sb_desc d = {.n = 8u, .replicas = 4u, .steps = 5u,
                             .variant = BM_COMB_SB_BALLISTIC, .dt = 0.5f,
                             .a0 = 1.0f, .seed = 1ull};
        CHECK(bm_cpu_comb_sb_f32(&d, J, NULL, sp, en, NULL, NULL, NULL, NULL) ==
                  BM_ERR_NONFINITE,
              "SB NAN -> NONFINITE");

        bm_comb_pt_desc dp = {.n = 8u, .replicas = 4u, .sweeps = 5u,
                              .swap_interval = 1u, .beta_min = 0.1f,
                              .beta_max = 1.0f, .seed = 1ull};
        J[1] = INFINITY;
        CHECK(bm_cpu_comb_pt_f32(&dp, J, NULL, bad_init, sp, en, NULL, NULL,
                                 NULL, NULL, NULL) == BM_ERR_NONFINITE,
              "PT NONFINITE > RANGE");
        J[1] = 0.5f;
        CHECK(bm_cpu_comb_pt_f32(&dp, J, NULL, bad_init, sp, en, NULL, NULL,
                                 NULL, NULL, NULL) == BM_ERR_RANGE,
              "PT invalid init_spins -> RANGE");
    }
    {
        float coords[16] = {0, 0, 1, 0, 1, 1, 0, 1, 2, 0, 2, 1, 3, 0, 3, 1};
        coords[3] = NAN;
        uint32_t bad_tour[8] = {0, 0, 1, 2, 3, 4, 5, 6};
        uint32_t out_t[8];
        float out_l[1];
        bm_comb_tsp_desc d = {.n = 8u, .batch = 1u, .max_iters = 10u,
                              .input_kind = BM_COMB_TSP_COORDS_2D};
        CHECK(bm_cpu_comb_tsp_2opt_f32(&d, coords, bad_tour, out_t, out_l, NULL,
                                       NULL, NULL, NULL) == BM_ERR_NONFINITE,
              "TSP NONFINITE > RANGE");
        coords[3] = 0.0f;
        CHECK(bm_cpu_comb_tsp_2opt_f32(&d, coords, bad_tour, out_t, out_l, NULL,
                                       NULL, NULL, NULL) == BM_ERR_RANGE,
              "TSP bad tour -> RANGE");
    }
    {
        uint32_t rp[4] = {0u, 2u, 2u, 2u};
        uint32_t ci[2] = {99u, 2u};
        float cap[2] = {-5.0f, NAN};
        float fl[2], out_mf[1];
        bm_comb_maxflow_desc d = {.n_verts = 3u, .n_edges = 2u, .batch = 1u,
                                  .source = 0u, .sink = 2u};
        CHECK(bm_cpu_comb_maxflow_f32(&d, rp, ci, cap, fl, out_mf, NULL, NULL,
                                      NULL) == BM_ERR_NONFINITE,
              "MF NONFINITE > RANGE");
        cap[1] = 1.0f;
        CHECK(bm_cpu_comb_maxflow_f32(&d, rp, ci, cap, fl, out_mf, NULL, NULL,
                                      NULL) == BM_ERR_RANGE,
              "MF negative/bad idx -> RANGE");
    }
    {
        uint32_t cp[3] = {0u, 2u, 4u};
        int32_t cl[4] = {1, 0, 2, -1};
        uint8_t asg[4];
        uint32_t un[1];
        bm_comb_sat_desc d = {.n_vars = 4u, .n_clauses = 2u, .nnz = 4u,
                              .replicas = 1u, .max_flips = 10u};
        CHECK(bm_cpu_comb_sat_u32(&d, cp, cl, asg, un, NULL, NULL, NULL, NULL,
                                  NULL) == BM_ERR_RANGE,
              "SAT literal 0 -> RANGE");
    }
}

// ---------------------------------------------------------------------------
// 2. SB QUBO CPU tests
// ---------------------------------------------------------------------------

static void test_cpu_sb(void)
{
    {
        const uint32_t n = 14u, R = 64u;
        float J[14 * 14], h[14];
        fill_sym_ising(n, J, h, 1.0f, 15801ull);
        const double gs = brute_force_ising_ground(n, J, h);

        int8_t sp1[64 * 14], sp2[64 * 14], bsp[14];
        float en1[64], en2[64], ben = 0.0f;
        bm_comb_info info;
        for (uint32_t var = 0u; var < 2u; var++) {
            bm_comb_sb_desc d = {.n = n, .replicas = R, .steps = 160u,
                                 .variant = var, .dt = 0.7f, .a0 = 1.0f,
                                 .c0 = 0.0f, .seed = 42ull};
            CHECK_OK(bm_cpu_comb_sb_f32(&d, J, h, sp1, en1, bsp, &ben, NULL,
                                        &info),
                     "CPU SB N=14");
            audit_ising_outputs(n, R, J, h, sp1, en1, 1e-5, "CPU SB N=14");
            CHECK(fabs((double)ben - gs) <= 1e-4 * fabs(gs) + 1e-5,
                  "CPU SB var=%u missed ground state got=%.6f gs=%.6f", var,
                  (double)ben, gs);
            CHECK(fabs((double)ben - exact_ising_energy_d(n, J, h, bsp)) <=
                      1e-4 * fabs(gs) + 1e-5,
                  "CPU SB best_spins mismatch");
            CHECK_OK(bm_cpu_comb_sb_f32(&d, J, h, sp2, en2, NULL, NULL, NULL,
                                        NULL),
                     "CPU SB deterministic repeat");
            CHECK(memcmp(sp1, sp2, sizeof sp1) == 0 &&
                      memcmp(en1, en2, sizeof en1) == 0,
                  "CPU SB non-deterministic");
        }
    }

    const float scales[2] = {1e-35f, 1e35f};
    for (int sc = 0; sc < 2; sc++) {
        const uint32_t n = 32u, R = 16u;
        float J[32 * 32], h[32];
        fill_sym_ising(n, J, h, scales[sc], 777ull + (uint64_t)sc);
        int8_t sp[16 * 32];
        float en[16];
        bm_comb_info info;
        bm_comb_sb_desc d = {.n = n, .replicas = R, .steps = 40u,
                             .variant = BM_COMB_SB_BALLISTIC, .dt = 0.7f,
                             .a0 = 1.0f, .seed = 99ull};
        CHECK_OK(bm_cpu_comb_sb_f32(&d, J, h, sp, en, NULL, NULL, NULL, &info),
                 "CPU SB extreme scale");
        audit_ising_outputs(n, R, J, h, sp, en, 1e-5, "CPU SB extreme");
        CHECK(isfinite(info.output_rms) && isfinite(info.output_peak) &&
                  info.output_rms > 0.0,
              "CPU SB extreme info nonfinite");
    }

    {
        const uint32_t n = 128u, R = 32u;
        float *J = (float *)malloc((size_t)n * n * sizeof(float));
        float *h = (float *)malloc(n * sizeof(float));
        int8_t *sp = (int8_t *)malloc((size_t)R * n);
        float *en = (float *)malloc(R * sizeof(float));
        fill_sym_ising(n, J, h, 0.2f, 5555ull);
        bm_comb_sb_desc d = {.n = n, .replicas = R, .steps = 30u,
                             .variant = BM_COMB_SB_DISCRETE, .dt = 0.8f,
                             .a0 = 1.0f, .seed = 123ull};
        CHECK_OK(bm_cpu_comb_sb_f32(&d, J, h, sp, en, NULL, NULL, NULL, NULL),
                 "CPU SB N=128");
        audit_ising_outputs(n, R, J, h, sp, en, 1e-5, "CPU SB N=128");
        free(J);
        free(h);
        free(sp);
        free(en);
    }
}

// ---------------------------------------------------------------------------
// 3. Parallel Tempering CPU tests (exact 2^N Boltzmann Z(beta) + zero drift)
// ---------------------------------------------------------------------------

static void test_cpu_pt(void)
{
    {
        const uint32_t n = 10u, R = 8u;
        float J[10 * 10], h[10];
        fill_sym_ising(n, J, h, 0.25f, 31415ull);
        const float bmin = 0.2f, bmax = 1.4f;
        const uint32_t sweeps = 2400u;

        double exact_mean[8], exact_std[8], betas[8];
        const double rat = log((double)bmax / (double)bmin);
        for (uint32_t t = 0u; t < R; t++) {
            betas[t] = (double)bmin * exp(rat * ((double)t / (double)(R - 1u)));
        }
        double e_all[1024], e_min = INFINITY;
        int8_t tmp[10];
        for (uint32_t m = 0u; m < (1u << n); m++) {
            for (uint32_t i = 0u; i < n; i++) {
                tmp[i] = ((m >> i) & 1u) ? (int8_t)1 : (int8_t)-1;
            }
            e_all[m] = exact_ising_energy_d(n, J, h, tmp);
            if (e_all[m] < e_min) e_min = e_all[m];
        }
        for (uint32_t t = 0u; t < R; t++) {
            double Z = 0.0, sE = 0.0, sE2 = 0.0;
            for (uint32_t m = 0u; m < (1u << n); m++) {
                double w = exp(-betas[t] * (e_all[m] - e_min));
                Z += w;
                sE += w * e_all[m];
                sE2 += w * e_all[m] * e_all[m];
            }
            exact_mean[t] = sE / Z;
            exact_std[t] = sqrt(fmax(sE2 / Z - exact_mean[t] * exact_mean[t], 1e-12));
        }

        int8_t sp[8 * 10], bsp[10];
        float en[8], mn[8], ben = 0.0f;
        bm_comb_pt_desc d = {.n = n, .replicas = R, .sweeps = sweeps,
                             .swap_interval = 4u, .beta_min = bmin,
                             .beta_max = bmax, .seed = 2026ull};
        CHECK_OK(bm_cpu_comb_pt_f32(&d, J, h, NULL, sp, en, mn, bsp, &ben, NULL,
                                    NULL),
                 "CPU PT Boltzmann N=10");
        audit_ising_outputs(n, R, J, h, sp, en, 1e-5, "CPU PT N=10");
        for (uint32_t t = 0u; t < R; t++) {
            const double se_mc = exact_std[t] / sqrt((double)sweeps / 16.0);
            const double z = fabs((double)mn[t] - exact_mean[t]) /
                             fmax(se_mc, 0.05);
            CHECK(z < 4.0,
                  "CPU PT Boltzmann t=%u got=%.4f exact=%.4f std=%.4f z=%.2f",
                  t, (double)mn[t], exact_mean[t], exact_std[t], z);
        }
    }

    {
        const uint32_t n = 64u, R = 16u;
        float *J = (float *)malloc((size_t)n * n * sizeof(float));
        float *h = (float *)malloc(n * sizeof(float));
        int8_t *sp = (int8_t *)malloc((size_t)R * n);
        float *en = (float *)malloc(R * sizeof(float));
        float *mn = (float *)malloc(R * sizeof(float));
        fill_sym_ising(n, J, h, 0.1f, 888ull);
        bm_comb_pt_desc d = {.n = n, .replicas = R, .sweeps = 1000u,
                             .swap_interval = 10u, .beta_min = 0.1f,
                             .beta_max = 1.5f, .seed = 1234ull};
        CHECK_OK(bm_cpu_comb_pt_f32(&d, J, h, NULL, sp, en, mn, NULL, NULL,
                                    NULL, NULL),
                 "CPU PT 1000 sweeps");
        audit_ising_outputs(n, R, J, h, sp, en, 1e-5, "CPU PT 1000sw");

        const float js[2] = {1e-35f, 1e35f};
        const float bs[2] = {1e34f, 1e-36f};
        for (int k = 0; k < 2; k++) {
            fill_sym_ising(n, J, h, js[k], 900ull + (uint64_t)k);
            bm_comb_pt_desc de = {.n = n, .replicas = R, .sweeps = 40u,
                                  .swap_interval = 4u, .beta_min = bs[k],
                                  .beta_max = bs[k] * 5.0f, .seed = 42ull};
            CHECK_OK(bm_cpu_comb_pt_f32(&de, J, h, NULL, sp, en, mn, NULL, NULL,
                                        NULL, NULL),
                     "CPU PT extreme scale");
            audit_ising_outputs(n, R, J, h, sp, en, 1e-5, "CPU PT extreme");
        }
        free(J);
        free(h);
        free(sp);
        free(en);
        free(mn);
    }
}

// ---------------------------------------------------------------------------
// 4. TSP 2-Opt + Or-Opt1 CPU tests
// ---------------------------------------------------------------------------

static double brute_tsp_8(const float *coords)
{
    uint32_t p[7] = {1, 2, 3, 4, 5, 6, 7};
    double best = INFINITY;
    for (;;) {
        uint32_t t[8] = {0, p[0], p[1], p[2], p[3], p[4], p[5], p[6]};
        double l = exact_tsp_length_d(coords, 8u, BM_COMB_TSP_COORDS_2D, t);
        if (l < best) best = l;
        int i = 5;
        while (i >= 0 && p[i] >= p[i + 1]) i--;
        if (i < 0) break;
        int j = 6;
        while (p[j] <= p[i]) j--;
        uint32_t tmp = p[i];
        p[i] = p[j];
        p[j] = tmp;
        for (int a = i + 1, b = 6; a < b; a++, b--) {
            tmp = p[a];
            p[a] = p[b];
            p[b] = tmp;
        }
    }
    return best;
}

static void test_cpu_tsp(void)
{
    {
        rng64 rng = {15804ull};
        float coords[16];
        for (uint32_t i = 0u; i < 16u; i++) coords[i] = (float)rng_u01(&rng);
        const double opt = brute_tsp_8(coords);
        uint32_t tours[32 * 8], conv[32], iters[32];
        float lens[32];
        bm_comb_tsp_desc d = {.n = 8u, .batch = 32u, .max_iters = 500u,
                              .input_kind = BM_COMB_TSP_COORDS_2D,
                              .seed = 77ull, .flags = BM_COMB_TSP_FLAG_OR_OPT1};
        CHECK_OK(bm_cpu_comb_tsp_2opt_f32(&d, coords, NULL, tours, lens, conv,
                                          iters, NULL, NULL),
                 "CPU TSP N=8");
        audit_tsp_outputs(&d, coords, NULL, tours, lens, conv, "CPU TSP N=8");
        float best = lens[0];
        for (uint32_t b = 1u; b < 32u; b++) if (lens[b] < best) best = lens[b];
        CHECK(fabs((double)best - opt) <= 1e-4 * opt,
              "CPU TSP N=8 missed opt got=%.6f opt=%.6f", (double)best, opt);
    }

    {
        const uint32_t n = 32u, B = 16u;
        float coords[32 * 2];
        for (uint32_t i = 0u; i < n; i++) {
            double ang = 2.0 * M_PI * (double)i / (double)n;
            coords[2u * i] = (float)cos(ang);
            coords[2u * i + 1u] = (float)sin(ang);
        }
        const double exact_perim = 2.0 * (double)n * sin(M_PI / (double)n);
        uint32_t init_t[16 * 32], out_t[16 * 32], conv[16];
        float lens[16];
        rng64 rng = {4242ull};
        for (uint32_t b = 0u; b < B; b++) {
            uint32_t *tb = init_t + b * n;
            for (uint32_t i = 0u; i < n; i++) tb[i] = i;
            for (uint32_t i = n - 1u; i > 0u; i--) {
                uint32_t j = (uint32_t)(rng_u64(&rng) % (i + 1u));
                uint32_t tmp = tb[i];
                tb[i] = tb[j];
                tb[j] = tmp;
            }
        }
        bm_comb_tsp_desc d = {.n = n, .batch = B, .max_iters = 2000u,
                              .input_kind = BM_COMB_TSP_COORDS_2D,
                              .flags = BM_COMB_TSP_FLAG_OR_OPT1};
        CHECK_OK(bm_cpu_comb_tsp_2opt_f32(&d, coords, init_t, out_t, lens, conv,
                                          NULL, NULL, NULL),
                 "CPU TSP 32-gon");
        audit_tsp_outputs(&d, coords, init_t, out_t, lens, conv, "CPU TSP 32g");
        for (uint32_t b = 0u; b < B; b++) {
            CHECK(fabs((double)lens[b] - exact_perim) <= 1e-4 * exact_perim,
                  "CPU TSP 32-gon b=%u len=%.6f exact=%.6f", b, (double)lens[b],
                  exact_perim);
        }
    }

    {
        const uint32_t n = 24u, B = 8u;
        float geom3[8 * 24 * 3];
        rng64 rng = {555ull};
        for (uint32_t i = 0u; i < 8u * 24u * 3u; i++) {
            geom3[i] = (float)rng_u01(&rng);
        }
        uint32_t out_t[8 * 24], conv[8];
        float lens[8];
        bm_comb_tsp_desc d3 = {.n = n, .batch = B, .max_iters = 500u,
                               .input_kind = BM_COMB_TSP_COORDS_3D,
                               .seed = 9ull,
                               .flags = BM_COMB_TSP_FLAG_FIRST_IMP |
                                        BM_COMB_TSP_FLAG_BATCHED_GEOM};
        CHECK_OK(bm_cpu_comb_tsp_2opt_f32(&d3, geom3, NULL, out_t, lens, conv,
                                          NULL, NULL, NULL),
                 "CPU TSP 3D batched");
        audit_tsp_outputs(&d3, geom3, NULL, out_t, lens, conv, "CPU TSP 3D");

        float dmat[24 * 24];
        for (uint32_t i = 0u; i < n; i++) {
            dmat[i * n + i] = 0.0f;
            for (uint32_t j = i + 1u; j < n; j++) {
                float v = 0.1f + (float)rng_u01(&rng);
                dmat[i * n + j] = v;
                dmat[j * n + i] = v;
            }
        }
        bm_comb_tsp_desc dm = {.n = n, .batch = B, .max_iters = 500u,
                               .input_kind = BM_COMB_TSP_DIST_MAT,
                               .seed = 11ull};
        CHECK_OK(bm_cpu_comb_tsp_2opt_f32(&dm, dmat, NULL, out_t, lens, conv,
                                          NULL, NULL, NULL),
                 "CPU TSP DistMat");
        audit_tsp_outputs(&dm, dmat, NULL, out_t, lens, conv, "CPU TSP DM");

        const float scales[2] = {1e-35f, 1e35f};
        for (int s = 0; s < 2; s++) {
            float sc2[24 * 2];
            for (uint32_t i = 0u; i < 48u; i++) {
                sc2[i] = (0.1f + (float)rng_u01(&rng)) * scales[s];
            }
            bm_comb_tsp_desc de = {.n = n, .batch = 4u, .max_iters = 300u,
                                   .input_kind = BM_COMB_TSP_COORDS_2D,
                                   .seed = 22ull};
            CHECK_OK(bm_cpu_comb_tsp_2opt_f32(&de, sc2, NULL, out_t, lens, conv,
                                              NULL, NULL, NULL),
                     "CPU TSP extreme");
            audit_tsp_outputs(&de, sc2, NULL, out_t, lens, conv, "CPU TSP ext");
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Exact Primal-Dual LAP CPU tests
// ---------------------------------------------------------------------------

static double brute_lap_8(const float *C)
{
    uint32_t p[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    double best = INFINITY;
    for (;;) {
        double s = 0.0;
        for (uint32_t i = 0u; i < 8u; i++) s += (double)C[i * 8u + p[i]];
        if (s < best) best = s;
        int i = 6;
        while (i >= 0 && p[i] >= p[i + 1]) i--;
        if (i < 0) break;
        int j = 7;
        while (p[j] <= p[i]) j--;
        uint32_t tmp = p[i];
        p[i] = p[j];
        p[j] = tmp;
        for (int a = i + 1, b = 7; a < b; a++, b--) {
            tmp = p[a];
            p[a] = p[b];
            p[b] = tmp;
        }
    }
    return best;
}

static void test_cpu_lap(void)
{
    {
        const uint32_t n = 8u, B = 12u;
        float C[12 * 64];
        rng64 rng = {15805ull};
        for (uint32_t b = 0u; b < B; b++) {
            float *Cb = C + b * 64u;
            for (uint32_t k = 0u; k < 64u; k++) {
                if (b == 0u) Cb[k] = 0.0f;
                else if (b == 1u) Cb[k] = -3.0f;
                else if (b == 2u) Cb[k] = (float)((int)(rng_u64(&rng) % 5u) - 2);
                else Cb[k] = rng_sym(&rng) * 100.0f;
            }
        }
        uint32_t asg[12 * 8];
        float u[12 * 8], v[12 * 8], tot[12];
        bm_comb_lap_desc d = {.n = n, .batch = B};
        CHECK_OK(bm_cpu_comb_lap_f32(&d, C, asg, u, v, tot, NULL, NULL),
                 "CPU LAP N=8");
        audit_lap_outputs(n, B, C, asg, u, v, tot, 1e-5, "CPU LAP N=8");
        for (uint32_t b = 0u; b < B; b++) {
            double opt = brute_lap_8(C + b * 64u);
            CHECK(fabs((double)tot[b] - opt) <= 1e-4 * fmax(fabs(opt), 1.0),
                  "CPU LAP N=8 b=%u got=%.6f opt=%.6f", b, (double)tot[b], opt);
        }
    }

    const uint32_t ns[5] = {1u, 31u, 64u, 128u, 256u};
    rng64 rng = {1999ull};
    for (int idx = 0; idx < 5; idx++) {
        const uint32_t n = ns[idx], B = (n <= 64u) ? 8u : 2u;
        float *C = (float *)malloc((size_t)B * n * n * sizeof(float));
        uint32_t *asg = (uint32_t *)malloc((size_t)B * n * sizeof(uint32_t));
        float *u = (float *)malloc((size_t)B * n * sizeof(float));
        float *v = (float *)malloc((size_t)B * n * sizeof(float));
        float *tot = (float *)malloc(B * sizeof(float));
        for (size_t k = 0u; k < (size_t)B * n * n; k++) C[k] = rng_sym(&rng) * 10.0f;
        bm_comb_lap_desc d = {.n = n, .batch = B};
        CHECK_OK(bm_cpu_comb_lap_f32(&d, C, asg, u, v, tot, NULL, NULL),
                 "CPU LAP multi-N");
        audit_lap_outputs(n, B, C, asg, u, v, tot, 1e-5, "CPU LAP multi-N");
        free(C);
        free(asg);
        free(u);
        free(v);
        free(tot);
    }

    const float scales[2] = {1e-35f, 1e35f};
    for (int s = 0; s < 2; s++) {
        const uint32_t n = 32u, B = 4u;
        float C[4 * 32 * 32], u[4 * 32], v[4 * 32], tot[4];
        uint32_t asg[4 * 32];
        for (size_t k = 0u; k < 4u * 32u * 32u; k++) C[k] = rng_sym(&rng) * scales[s];
        bm_comb_lap_desc d = {.n = n, .batch = B};
        CHECK_OK(bm_cpu_comb_lap_f32(&d, C, asg, u, v, tot, NULL, NULL),
                 "CPU LAP extreme");
        audit_lap_outputs(n, B, C, asg, u, v, tot, 1e-5, "CPU LAP ext");
    }
}

// ---------------------------------------------------------------------------
// 6. ProbSAT / WalkSAT CPU tests
// ---------------------------------------------------------------------------

static void test_cpu_sat(void)
{
    const uint32_t N = 100u, M = 400u, R = 32u;
    uint32_t *cp = (uint32_t *)malloc((M + 1u) * sizeof(uint32_t));
    int32_t *cl = (int32_t *)malloc((size_t)M * 3u * sizeof(int32_t));
    uint8_t *asg = (uint8_t *)malloc((size_t)R * N);
    uint32_t *un = (uint32_t *)malloc(R * sizeof(uint32_t));
    uint32_t *fl = (uint32_t *)malloc(R * sizeof(uint32_t));
    uint8_t *ba = (uint8_t *)malloc(N);
    uint32_t bu = 999u;
    make_planted_3sat(N, M, 15806ull, cp, cl);

    for (uint32_t mode = 0u; mode < 3u; mode++) {
        bm_comb_sat_desc d = {.n_vars = N, .n_clauses = M, .nnz = M * 3u,
                              .replicas = R, .max_flips = 20000u, .mode = mode,
                              .seed = 42ull + mode};
        bm_comb_info info;
        CHECK_OK(bm_cpu_comb_sat_u32(&d, cp, cl, asg, un, fl, ba, &bu, NULL,
                                     &info),
                 "CPU SAT planted 3-SAT");
        audit_sat_outputs(N, M, R, cp, cl, asg, un, "CPU SAT 3-SAT");
        CHECK(info.converged_count > 0u && bu == 0u,
              "CPU SAT mode=%u failed to solve planted 3-SAT (best_unsat=%u)",
              mode, bu);
    }
    free(cp);
    free(cl);
    free(asg);
    free(un);
    free(fl);
    free(ba);

    {
        uint32_t dp[5] = {0u, 3u, 6u, 8u, 10u};
        int32_t dl[10] = {1, 1, 2, 1, -1, 3, -2, 3, -3, 1};
        uint8_t da[8 * 3];
        uint32_t du[8];
        bm_comb_sat_desc d = {.n_vars = 3u, .n_clauses = 4u, .nnz = 10u,
                              .replicas = 8u, .max_flips = 200u, .seed = 7ull};
        CHECK_OK(bm_cpu_comb_sat_u32(&d, dp, dl, da, du, NULL, NULL, NULL, NULL,
                                     NULL),
                 "CPU SAT dup/taut");
        audit_sat_outputs(3u, 4u, 8u, dp, dl, da, du, "CPU SAT dup/taut");
        uint32_t solved = 0u;
        for (uint32_t r = 0u; r < 8u; r++) if (du[r] == 0u) solved++;
        CHECK(solved == 8u, "CPU SAT dup/taut all should solve");
    }

    {
        uint32_t pp[23];
        int32_t pl[64];
        uint32_t mc = 0u, pos = 0u;
        for (uint32_t p = 0u; p < 4u; p++) {
            pp[mc++] = pos;
            for (uint32_t h = 0u; h < 3u; h++) pl[pos++] = (int32_t)(p * 3u + h + 1u);
        }
        for (uint32_t h = 0u; h < 3u; h++) {
            for (uint32_t p1 = 0u; p1 < 4u; p1++) {
                for (uint32_t p2 = p1 + 1u; p2 < 4u; p2++) {
                    pp[mc++] = pos;
                    pl[pos++] = -(int32_t)(p1 * 3u + h + 1u);
                    pl[pos++] = -(int32_t)(p2 * 3u + h + 1u);
                }
            }
        }
        pp[mc] = pos;
        uint8_t pa[16 * 12];
        uint32_t pu[16];
        bm_comb_sat_desc d = {.n_vars = 12u, .n_clauses = mc, .nnz = pos,
                              .replicas = 16u, .max_flips = 500u, .seed = 11ull};
        CHECK_OK(bm_cpu_comb_sat_u32(&d, pp, pl, pa, pu, NULL, NULL, NULL, NULL,
                                     NULL),
                 "CPU SAT PHP(4,3)");
        audit_sat_outputs(12u, mc, 16u, pp, pl, pa, pu, "CPU SAT PHP(4,3)");
        for (uint32_t r = 0u; r < 16u; r++) {
            CHECK(pu[r] >= 1u, "PHP(4,3) is UNSAT, restart %u got 0", r);
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Max-Flow / Min-Cut CPU tests
// ---------------------------------------------------------------------------

static void test_cpu_maxflow(void)
{
    {
        uint32_t rp[4] = {0u, 1u, 2u, 2u};
        uint32_t ci[2] = {1u, 2u};
        float cap[2] = {10.0f, 3.0f}, fl[2], mf[1];
        uint8_t cut[3];
        bm_comb_maxflow_desc d = {.n_verts = 3u, .n_edges = 2u, .batch = 1u,
                                  .source = 0u, .sink = 2u};
        CHECK_OK(bm_cpu_comb_maxflow_f32(&d, rp, ci, cap, fl, mf, cut, NULL,
                                         NULL),
                 "CPU MF 3-chain");
        audit_maxflow_outputs(&d, rp, ci, cap, fl, mf, cut, 1, "CPU MF 3-ch");
        CHECK(cut[0] == 1u && cut[1] == 1u && cut[2] == 0u,
              "CPU MF 3-chain cut must be {0,1}");
    }

    {
        uint32_t rp[5] = {0u, 4u, 7u, 9u, 9u};
        uint32_t ci[9] = {0u, 1u, 1u, 2u, 2u, 3u, 0u, 1u, 3u};
        float cap[9] = {9.0f, 4.0f, 5.0f, 7.0f, 3.0f, 6.0f, 2.0f, 4.0f, 8.0f};
        float fl[9], mf[1];
        uint8_t cut[4];
        bm_comb_maxflow_desc d = {.n_verts = 4u, .n_edges = 9u, .batch = 1u,
                                  .source = 0u, .sink = 3u};
        CHECK_OK(bm_cpu_comb_maxflow_f32(&d, rp, ci, cap, fl, mf, cut, NULL,
                                         NULL),
                 "CPU MF multi/anti/self");
        audit_maxflow_outputs(&d, rp, ci, cap, fl, mf, cut, 1, "CPU MF multi");
    }

    {
        uint32_t rp[5] = {0u, 0u, 0u, 0u, 0u};
        float mf[1];
        uint8_t cut[4];
        bm_comb_maxflow_desc d = {.n_verts = 4u, .n_edges = 0u, .batch = 1u,
                                  .source = 0u, .sink = 3u};
        CHECK_OK(bm_cpu_comb_maxflow_f32(&d, rp, NULL, NULL, NULL, mf, cut,
                                         NULL, NULL),
                 "CPU MF E=0");
        CHECK(mf[0] == 0.0f && cut[0] == 1u && cut[3] == 0u, "CPU MF E=0 val");
    }

    {
        const uint32_t V = 300u, E = 299u;
        uint32_t *rp = (uint32_t *)malloc((V + 1u) * sizeof(uint32_t));
        uint32_t *ci = (uint32_t *)malloc(E * sizeof(uint32_t));
        float *cap = (float *)malloc(E * sizeof(float));
        float *fl = (float *)malloc(E * sizeof(float));
        uint8_t *cut = (uint8_t *)malloc(V);
        float mf[1];
        for (uint32_t u = 0u; u < E; u++) {
            rp[u] = u;
            ci[u] = u + 1u;
            cap[u] = (u == 177u) ? 2.5f : (10.0f + (float)(u % 7u));
        }
        rp[E] = E;
        rp[V] = E;
        bm_comb_maxflow_desc d = {.n_verts = V, .n_edges = E, .batch = 1u,
                                  .source = 0u, .sink = V - 1u};
        CHECK_OK(bm_cpu_comb_maxflow_f32(&d, rp, ci, cap, fl, mf, cut, NULL,
                                         NULL),
                 "CPU MF chain 300");
        audit_maxflow_outputs(&d, rp, ci, cap, fl, mf, cut, 1, "CPU MF ch300");
        free(rp);
        free(ci);
        free(cap);
        free(fl);
        free(cut);
    }

    {
        csr_graph g = make_grid_graph(16u, 16u, 1.0f, 15807ull);
        const uint32_t B = 8u;
        float *caps = (float *)malloc((size_t)B * g.E * sizeof(float));
        float *fls = (float *)malloc((size_t)B * g.E * sizeof(float));
        float *mfs = (float *)malloc(B * sizeof(float));
        uint8_t *cuts = (uint8_t *)malloc((size_t)B * g.V);
        rng64 rng = {707ull};
        for (uint32_t b = 0u; b < B; b++) {
            float sc = (b == 6u) ? 1e-35f : ((b == 7u) ? 1e35f : 1.0f);
            for (uint32_t e = 0u; e < g.E; e++) {
                caps[(size_t)b * g.E + e] =
                    (0.1f + (float)rng_u01(&rng)) * sc;
            }
        }
        bm_comb_maxflow_desc d = {.n_verts = g.V, .n_edges = g.E, .batch = B,
                                  .source = 0u, .sink = g.V - 1u};
        CHECK_OK(bm_cpu_comb_maxflow_f32(&d, g.rp, g.ci, caps, fls, mfs, cuts,
                                         NULL, NULL),
                 "CPU MF 16x16 B=8 + extreme");
        audit_maxflow_outputs(&d, g.rp, g.ci, caps, fls, mfs, cuts, 1,
                              "CPU MF grid");
        free(caps);
        free(fls);
        free(mfs);
        free(cuts);
        free_graph(&g);
    }

    // The cut network the vs case uses, whose gaps fire often enough for the
    // solver to switch to height classes: this is the case that exercises that
    // path, and the one that made the classes worth having.
    {
        csr_graph g = make_cut_grid(4096u, 90210ull);
        float *caps = (float *)malloc((size_t)g.E * sizeof(float));
        float *fls = (float *)malloc((size_t)g.E * sizeof(float));
        float mf = 0.0f;
        uint8_t *cuts = (uint8_t *)malloc((size_t)g.V);
        for (uint32_t e = 0u; e < g.E; e++) caps[e] = g.cap[e];
        bm_comb_maxflow_desc d = {.n_verts = g.V, .n_edges = g.E, .batch = 1u,
                                  .source = 0u, .sink = g.V - 1u};
        CHECK_OK(bm_cpu_comb_maxflow_f32(&d, g.rp, g.ci, caps, fls, &mf, cuts,
                                         NULL, NULL),
                 "CPU MF cut grid 4096");
        audit_maxflow_outputs(&d, g.rp, g.ci, caps, fls, &mf, cuts, 1,
                              "CPU MF cut grid 4096");
        free(caps);
        free(fls);
        free(cuts);
        free_graph(&g);
    }
}

// Randomised cross-check of the CPU max-flow against the pure-double
// Edmonds-Karp reference above: self loops, parallel edges, zero capacities,
// disconnected pieces, extreme scales, batches and arbitrary source/sink, none
// of which the fixed cases cover. audit_maxflow_outputs also proves the
// returned flow obeys its capacity bounds, is conserved at every interior
// vertex, and that the returned cut costs exactly the max-flow value.
static void test_cpu_maxflow_random(void)
{
    rng64 rng = {0xA5A5F00Dull};
    for (uint32_t trial = 0u; trial < 240u; trial++) {
        const uint32_t V = 2u + (uint32_t)(rng_u64(&rng) % 61u);
        const uint32_t B = 1u + (uint32_t)(rng_u64(&rng) % 3u);
        const uint32_t E = (uint32_t)(rng_u64(&rng) % (4ull * V + 1ull));
        const uint32_t ne = E > 0u ? E : 1u;
        uint32_t *rp = (uint32_t *)calloc((size_t)V + 1u, sizeof(uint32_t));
        uint32_t *ci = (uint32_t *)malloc((size_t)ne * sizeof(uint32_t));
        uint32_t *row = (uint32_t *)malloc((size_t)ne * sizeof(uint32_t));
        uint32_t *cur = (uint32_t *)malloc((size_t)V * sizeof(uint32_t));
        uint32_t *deg = (uint32_t *)calloc((size_t)V, sizeof(uint32_t));
        float *cap = (float *)malloc((size_t)ne * B * sizeof(float));
        float *fl = (float *)malloc((size_t)ne * B * sizeof(float));
        float *mfs = (float *)malloc((size_t)B * sizeof(float));
        uint8_t *cuts = (uint8_t *)malloc((size_t)B * V);
        if (rp == NULL || ci == NULL || row == NULL || cur == NULL ||
            deg == NULL || cap == NULL || fl == NULL || mfs == NULL ||
            cuts == NULL) {
            CHECK(0, "CPU MF random: out of memory");
            free(rp); free(ci); free(row); free(cur); free(deg);
            free(cap); free(fl); free(mfs); free(cuts);
            return;
        }
        for (uint32_t e = 0u; e < E; e++) {
            row[e] = (uint32_t)(rng_u64(&rng) % V);
            deg[row[e]]++;
        }
        uint32_t acc = 0u;
        for (uint32_t u = 0u; u < V; u++) {
            rp[u] = acc;
            acc += deg[u];
        }
        rp[V] = acc;
        memcpy(cur, rp, (size_t)V * sizeof(uint32_t));
        for (uint32_t e = 0u; e < E; e++) {
            const uint64_t pick = rng_u64(&rng) % 4u;
            uint32_t v;
            if (pick == 0u) {
                v = row[e];
            } else if (pick == 1u) {
                v = (row[e] + 1u) % V;
            } else {
                v = (uint32_t)(rng_u64(&rng) % V);
            }
            ci[cur[row[e]]++] = v;
        }
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t e = 0u; e < E; e++) {
                const uint64_t k = rng_u64(&rng) % 8u;
                float c;
                if (k == 0u) {
                    c = 0.0f;
                } else if (k == 1u) {
                    c = 1e-30f;
                } else if (k == 2u) {
                    c = 1e30f;
                } else if (k == 3u) {
                    c = 1.0f;
                } else {
                    c = (float)(0.001 + 10.0 * rng_u01(&rng));
                }
                cap[(size_t)b * E + e] = c;
            }
        }
        uint32_t s = (uint32_t)(rng_u64(&rng) % V);
        uint32_t t = (uint32_t)(rng_u64(&rng) % V);
        if (t == s) t = (s + 1u) % V;
        bm_comb_maxflow_desc d = {.n_verts = V, .n_edges = E, .batch = B,
                                  .source = s, .sink = t, .max_waves = 0u,
                                  .flags = 0u};
        char tag[64];
        snprintf(tag, sizeof tag, "CPU MF rnd%u(V%u,E%u,B%u)", trial, V, E, B);
        CHECK_OK(bm_cpu_comb_maxflow_f32(&d, rp, ci, cap, fl, mfs, cuts, NULL,
                                         NULL),
                 tag);
        audit_maxflow_outputs(&d, rp, ci, cap, fl, mfs, cuts, 1, tag);
        free(rp); free(ci); free(row); free(cur); free(deg);
        free(cap); free(fl); free(mfs); free(cuts);
    }

    // Nested s-t paths of length 2, 4, 6, ...: one distinct shortest-path
    // length per unit of flow, which is the shape that costs a level-graph
    // solver the most phases. It is also the shape a random CSR never makes,
    // and every path saturating independently is easy to get wrong.
    for (uint32_t k = 1u; k <= 24u; k++) {
        uint32_t V = 2u;
        for (uint32_t i = 1u; i <= k; i++) V += 2u * i;
        uint32_t *rp = (uint32_t *)calloc((size_t)V + 1u, sizeof(uint32_t));
        const uint32_t E = V - 2u;
        uint32_t *ci = (uint32_t *)malloc((size_t)E * sizeof(uint32_t));
        float *cap = (float *)malloc((size_t)E * sizeof(float));
        float *fl = (float *)malloc((size_t)E * sizeof(float));
        float mf[1];
        uint8_t *cut = (uint8_t *)malloc((size_t)V);
        if (rp == NULL || ci == NULL || cap == NULL || fl == NULL ||
            cut == NULL) {
            CHECK(0, "CPU MF nested: out of memory");
            free(rp); free(ci); free(cap); free(fl); free(cut);
            return;
        }
        uint32_t next = 2u, e = 0u;
        for (uint32_t i = 1u; i <= k; i++) {
            const uint32_t hops = 2u * i;
            uint32_t prev = 0u;
            for (uint32_t h = 0u; h < hops; h++) {
                const uint32_t node = (h + 1u == hops) ? 1u : next++;
                rp[prev + 1u]++;
                ci[e] = node;
                cap[e] = 1.0f;
                e++;
                prev = node;
            }
        }
        CHECK(e == E, "CPU MF nested k=%u built %u of %u arcs", k, e, E);
        for (uint32_t u = 0u; u < V; u++) rp[u + 1u] += rp[u];
        bm_comb_maxflow_desc d = {.n_verts = V, .n_edges = E, .batch = 1u,
                                  .source = 0u, .sink = 1u, .max_waves = 0u,
                                  .flags = 0u};
        char tag[64];
        snprintf(tag, sizeof tag, "CPU MF nested k=%u (V=%u)", k, V);
        CHECK_OK(bm_cpu_comb_maxflow_f32(&d, rp, ci, cap, fl, mf, cut, NULL,
                                         NULL),
                 tag);
        audit_maxflow_outputs(&d, rp, ci, cap, fl, mf, cut, 1, tag);
        CHECK(mf[0] == (float)k, "%s flow=%.6f want %u", tag, (double)mf[0], k);
        free(rp); free(ci); free(cap); free(fl); free(cut);
    }

    // One grid at four scales that only differ by the exponent, in one batch:
    // the solve rescales by the largest capacity, so a row at 1e-35 next to a
    // row at 1e35 is where a scaling or residual-precision mistake shows up.
    {
        csr_graph g = make_grid_graph(12u, 12u, 1.0f, 60411ull);
        const uint32_t B = 4u;
        static const float scales[4] = {1e-35f, 1.0f, 1e35f, 1e-30f};
        float *caps = (float *)malloc((size_t)B * g.E * sizeof(float));
        float *fls = (float *)malloc((size_t)B * g.E * sizeof(float));
        float *mfs = (float *)malloc((size_t)B * sizeof(float));
        uint8_t *cuts = (uint8_t *)malloc((size_t)B * g.V);
        if (caps == NULL || fls == NULL || mfs == NULL || cuts == NULL) {
            CHECK(0, "CPU MF extreme scales: out of memory");
            free(caps); free(fls); free(mfs); free(cuts);
            free_graph(&g);
            return;
        }
        rng64 rng2 = {0x5CA1E5ull};
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t e = 0u; e < g.E; e++) {
                caps[(size_t)b * g.E + e] =
                    (0.05f + (float)rng_u01(&rng2)) * scales[b];
            }
        }
        bm_comb_maxflow_desc d = {.n_verts = g.V, .n_edges = g.E, .batch = B,
                                  .source = 0u, .sink = g.V - 1u,
                                  .max_waves = 0u, .flags = 0u};
        CHECK_OK(bm_cpu_comb_maxflow_f32(&d, g.rp, g.ci, caps, fls, mfs, cuts,
                                         NULL, NULL),
                 "CPU MF extreme scales");
        audit_maxflow_outputs(&d, g.rp, g.ci, caps, fls, mfs, cuts, 1,
                              "CPU MF extreme scales");
        free(caps); free(fls); free(mfs); free(cuts);
        free_graph(&g);
    }
}

// ---------------------------------------------------------------------------
// 8. 4-thread CPU concurrency stress (TSan clean)
// ---------------------------------------------------------------------------

static void *cpu_stress_worker(void *arg)
{
    uint64_t tid = (uint64_t)(uintptr_t)arg;
    float J[16 * 16], h[16], en[16];
    int8_t sp[16 * 16];
    fill_sym_ising(16u, J, h, 1.0f, 1000ull + tid);
    bm_comb_sb_desc sb = {.n = 16u, .replicas = 16u, .steps = 40u,
                          .variant = BM_COMB_SB_BALLISTIC, .dt = 0.7f,
                          .a0 = 1.0f, .seed = 10ull + tid};
    CHECK_OK(bm_cpu_comb_sb_f32(&sb, J, h, sp, en, NULL, NULL, NULL, NULL),
             "CPU stress SB");
    audit_ising_outputs(16u, 16u, J, h, sp, en, 1e-5, "stress SB");

    bm_comb_pt_desc pt = {.n = 16u, .replicas = 8u, .sweeps = 60u,
                          .swap_interval = 5u, .beta_min = 0.2f,
                          .beta_max = 1.5f, .seed = 20ull + tid};
    CHECK_OK(bm_cpu_comb_pt_f32(&pt, J, h, NULL, sp, en, NULL, NULL, NULL, NULL,
                                NULL),
             "CPU stress PT");
    audit_ising_outputs(16u, 8u, J, h, sp, en, 1e-5, "stress PT");

    float C[4 * 24 * 24], u[4 * 24], v[4 * 24], tot[4];
    uint32_t asg[4 * 24];
    rng64 rng = {300ull + tid};
    for (size_t k = 0u; k < 4u * 24u * 24u; k++) C[k] = rng_sym(&rng);
    bm_comb_lap_desc lp = {.n = 24u, .batch = 4u};
    CHECK_OK(bm_cpu_comb_lap_f32(&lp, C, asg, u, v, tot, NULL, NULL),
             "CPU stress LAP");
    audit_lap_outputs(24u, 4u, C, asg, u, v, tot, 1e-5, "stress LAP");

    csr_graph g = make_grid_graph(6u, 6u, 1.0f, 400ull + tid);
    float *fl = (float *)malloc(g.E * sizeof(float));
    uint8_t *cut = (uint8_t *)malloc(g.V);
    float mf[1];
    bm_comb_maxflow_desc dm = {.n_verts = g.V, .n_edges = g.E, .batch = 1u,
                               .source = 0u, .sink = g.V - 1u};
    CHECK_OK(bm_cpu_comb_maxflow_f32(&dm, g.rp, g.ci, g.cap, fl, mf, cut, NULL,
                                     NULL),
             "CPU stress MF");
    audit_maxflow_outputs(&dm, g.rp, g.ci, g.cap, fl, mf, cut, 1, "stress MF");
    free(fl);
    free(cut);
    free_graph(&g);
    return NULL;
}

static void test_cpu_concurrency(void)
{
    pthread_t th[4];
    for (uintptr_t i = 0u; i < 4u; i++) {
        CHECK(pthread_create(&th[i], NULL, cpu_stress_worker, (void *)i) == 0,
              "pthread_create cpu stress");
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
}

// ---------------------------------------------------------------------------
// Hardware (Metal GPU / AUTO / CPU / HETERO) helpers & tests
// ---------------------------------------------------------------------------

static bm_gpu_comb *create_ctx(id<MTLDevice> dev, id<MTLCommandQueue> q,
                               bm_comb_mode mode, const char *tag)
{
    bm_gpu_comb *ctx = NULL;
    char msg[8192] = {0};
    bm_status st = bm_gpu_comb_create((__bridge void *)dev, (__bridge void *)q,
                                      mode, &ctx, msg, sizeof msg);
    if (st != BM_OK) {
        fprintf(stderr, "FAIL create %s: st=%d msg=%s\n", tag, (int)st, msg);
        g_failures++;
        return NULL;
    }
    return ctx;
}

static id<MTLBuffer> make_shared(id<MTLDevice> dev, const void *src, size_t len)
{
    size_t sz = len < 16u ? 16u : len;
    id<MTLBuffer> b = [dev newBufferWithLength:sz
                                       options:MTLResourceStorageModeShared];
    if (src != NULL && len > 0u) memcpy(b.contents, src, len);
    else memset(b.contents, 0, sz);
    return b;
}

static id<MTLBuffer> make_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                  const void *src, size_t len)
{
    size_t sz = len < 16u ? 16u : len;
    id<MTLBuffer> p = [dev newBufferWithLength:sz
                                       options:MTLResourceStorageModePrivate];
    if (src != NULL && len > 0u) {
        id<MTLBuffer> s = make_shared(dev, src, sz);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:s sourceOffset:0 toBuffer:p destinationOffset:0 size:sz];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return p;
}

static void read_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                         id<MTLBuffer> priv, void *dst, size_t len)
{
    if (len == 0u) return;
    id<MTLBuffer> s = [dev newBufferWithLength:len
                                       options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:priv sourceOffset:0 toBuffer:s destinationOffset:0 size:len];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, s.contents, len);
}

static id<MTLBuffer> make_guarded(id<MTLDevice> dev, size_t payload,
                                  size_t *out_off)
{
    const size_t pad = 64u;
    const size_t off = pad + 4u; // off4 = 4u inside guard region
    const size_t tot = off + payload + pad;
    id<MTLBuffer> b = [dev newBufferWithLength:tot
                                       options:MTLResourceStorageModeShared];
    memset(b.contents, 0xA5, tot);
    *out_off = off;
    return b;
}

static void check_guards(id<MTLBuffer> b, size_t off, size_t payload,
                         const char *tag)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    size_t bad = 0u;
    for (size_t i = 0u; i < off; i++) if (p[i] != 0xA5u) bad++;
    for (size_t i = off + payload; i < b.length; i++) if (p[i] != 0xA5u) bad++;
    CHECK(bad == 0u, "%s guard canary corrupted (%zu bytes)", tag, bad);
}

static void test_hw_all_ops(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_comb *cg = create_ctx(dev, q, BM_COMB_GPU, "GPU");
    bm_gpu_comb *ca = create_ctx(dev, q, BM_COMB_AUTO, "AUTO");
    bm_gpu_comb *cc = create_ctx(dev, q, BM_COMB_CPU, "CPU");
    bm_gpu_comb *ch = create_ctx(dev, q, BM_COMB_HETERO, "HETERO");
    if (!cg || !ca || !cc || !ch) return;

    bm_gpu_comb *ctxs[4] = {cg, ca, cc, ch};
    const char *mnames[4] = {"GPU", "AUTO", "CPU", "HETERO"};

    // 1. SB across mma32 (N=16) and mma64 (N=96) and all 4 modes
    {
        const uint32_t ns[2] = {16u, 96u};
        for (int ni = 0; ni < 2; ni++) {
            const uint32_t n = ns[ni], R = 64u;
            float *J = (float *)malloc((size_t)n * n * sizeof(float));
            float *h = (float *)malloc(n * sizeof(float));
            fill_sym_ising(n, J, h, 0.5f, 2000ull + (uint64_t)ni);
            double gs = (n == 16u) ? brute_force_ising_ground(n, J, h) : 0.0;
            id<MTLBuffer> bJ = make_shared(dev, J, (size_t)n * n * 4u);
            id<MTLBuffer> bh = make_shared(dev, h, (size_t)n * 4u);
            id<MTLBuffer> bsp = make_shared(dev, NULL, (size_t)R * n);
            id<MTLBuffer> ben = make_shared(dev, NULL, (size_t)R * 4u);
            id<MTLBuffer> bbsp = make_shared(dev, NULL, n);
            id<MTLBuffer> bben = make_shared(dev, NULL, 4u);
            bm_comb_sb_desc d = {.n = n, .replicas = R, .steps = 120u,
                                 .variant = (uint32_t)ni, .dt = 0.7f,
                                 .a0 = 1.0f, .seed = 158ull};
            for (int m = 0; m < 4; m++) {
                bm_comb_info info;
                CHECK_OK(bm_gpu_comb_sb_f32(
                             ctxs[m], &d, (__bridge void *)bJ,
                             (__bridge void *)bh, (__bridge void *)bsp,
                             (__bridge void *)ben, (__bridge void *)bbsp,
                             (__bridge void *)bben, NULL, &info),
                         mnames[m]);
                audit_ising_outputs(n, R, J, h, (const int8_t *)bsp.contents,
                                    (const float *)ben.contents, 1e-4,
                                    mnames[m]);
                if (n == 16u) {
                    float best_e = *(const float *)bben.contents;
                    CHECK(fabs((double)best_e - gs) <= 1e-3 * fabs(gs) + 1e-4,
                          "HW SB %s N=16 got=%.5f gs=%.5f", mnames[m],
                          (double)best_e, gs);
                }
            }
            free(J);
            free(h);
        }
    }

    // 2. PT across GPU/AUTO/CPU/HETERO + exact Boltzmann N=10 on GPU
    {
        const uint32_t n = 10u, R = 8u;
        float J[10 * 10], h[10];
        fill_sym_ising(n, J, h, 0.25f, 31415ull);
        const float bmin = 0.2f, bmax = 1.4f;
        const uint32_t sweeps = 2000u;
        double e_all[1024], e_min = INFINITY;
        int8_t tmp[10];
        for (uint32_t m = 0u; m < 1024u; m++) {
            for (uint32_t i = 0u; i < n; i++) tmp[i] = ((m >> i) & 1u) ? 1 : -1;
            e_all[m] = exact_ising_energy_d(n, J, h, tmp);
            if (e_all[m] < e_min) e_min = e_all[m];
        }
        id<MTLBuffer> bJ = make_shared(dev, J, sizeof J);
        id<MTLBuffer> bh = make_shared(dev, h, sizeof h);
        id<MTLBuffer> bsp = make_shared(dev, NULL, R * n);
        id<MTLBuffer> ben = make_shared(dev, NULL, R * 4u);
        id<MTLBuffer> bmn = make_shared(dev, NULL, R * 4u);
        bm_comb_pt_desc d = {.n = n, .replicas = R, .sweeps = sweeps,
                             .swap_interval = 4u, .beta_min = bmin,
                             .beta_max = bmax, .seed = 999ull};
        CHECK_OK(bm_gpu_comb_pt_f32(cg, &d, (__bridge void *)bJ,
                                    (__bridge void *)bh, NULL,
                                    (__bridge void *)bsp, (__bridge void *)ben,
                                    (__bridge void *)bmn, NULL, NULL, NULL,
                                    NULL),
                 "GPU PT Boltzmann");
        audit_ising_outputs(n, R, J, h, (const int8_t *)bsp.contents,
                            (const float *)ben.contents, 1e-4, "GPU PT N=10");
        const float *mn = (const float *)bmn.contents;
        const double rat = log((double)bmax / (double)bmin);
        for (uint32_t t = 0u; t < R; t++) {
            double beta = (double)bmin * exp(rat * ((double)t / (double)(R - 1u)));
            double Z = 0.0, sE = 0.0, sE2 = 0.0;
            for (uint32_t m = 0u; m < 1024u; m++) {
                double w = exp(-beta * (e_all[m] - e_min));
                Z += w;
                sE += w * e_all[m];
                sE2 += w * e_all[m] * e_all[m];
            }
            double ex = sE / Z;
            double sd = sqrt(fmax(sE2 / Z - ex * ex, 1e-12));
            double se_mc = sd / sqrt((double)sweeps / 16.0);
            CHECK(fabs((double)mn[t] - ex) / fmax(se_mc, 0.05) < 4.0,
                  "GPU PT Boltzmann t=%u got=%.4f ex=%.4f", t, (double)mn[t],
                  ex);
        }

        const uint32_t n2 = 64u, R2 = 64u;
        float *J2 = (float *)malloc((size_t)n2 * n2 * 4u);
        float *h2 = (float *)malloc((size_t)n2 * 4u);
        fill_sym_ising(n2, J2, h2, 0.1f, 8888ull);
        id<MTLBuffer> bJ2 = make_shared(dev, J2, (size_t)n2 * n2 * 4u);
        id<MTLBuffer> bh2 = make_shared(dev, h2, (size_t)n2 * 4u);
        id<MTLBuffer> bsp2 = make_shared(dev, NULL, (size_t)R2 * n2);
        id<MTLBuffer> ben2 = make_shared(dev, NULL, (size_t)R2 * 4u);
        id<MTLBuffer> bmn2 = make_shared(dev, NULL, (size_t)R2 * 4u);
        bm_comb_pt_desc d2 = {.n = n2, .replicas = R2, .sweeps = 64u,
                              .swap_interval = 16u, .beta_min = 0.1f,
                              .beta_max = 1.2f, .seed = 158ull};
        for (int m = 0; m < 4; m++) {
            bm_comb_info info;
            CHECK_OK(bm_gpu_comb_pt_f32(
                         ctxs[m], &d2, (__bridge void *)bJ2,
                         (__bridge void *)bh2, NULL, (__bridge void *)bsp2,
                         (__bridge void *)ben2, (__bridge void *)bmn2, NULL,
                         NULL, NULL, &info),
                     mnames[m]);
            audit_ising_outputs(n2, R2, J2, h2, (const int8_t *)bsp2.contents,
                                (const float *)ben2.contents, 1e-4, mnames[m]);
        }
        free(J2);
        free(h2);

        // GPU PT global fallback (N=2056 > 2048)
        const uint32_t ng = 2056u, Rg = 2u;
        float *Jg = (float *)malloc((size_t)ng * ng * 4u);
        fill_sym_ising(ng, Jg, NULL, 0.02f, 8899ull);
        id<MTLBuffer> bJg = make_shared(dev, Jg, (size_t)ng * ng * 4u);
        id<MTLBuffer> bspg = make_shared(dev, NULL, (size_t)Rg * ng);
        id<MTLBuffer> beng = make_shared(dev, NULL, (size_t)Rg * 4u);
        bm_comb_pt_desc dpg = {.n = ng, .replicas = Rg, .sweeps = 2u,
                               .swap_interval = 1u, .beta_min = 0.2f,
                               .beta_max = 1.0f, .seed = 7ull};
        CHECK_OK(bm_gpu_comb_pt_f32(cg, &dpg, (__bridge void *)bJg, NULL, NULL,
                                    (__bridge void *)bspg,
                                    (__bridge void *)beng, NULL, NULL, NULL,
                                    NULL, NULL),
                 "GPU PT global fallback");
        audit_ising_outputs(ng, Rg, Jg, NULL, (const int8_t *)bspg.contents,
                            (const float *)beng.contents, 1e-4, "GPU PT glob");
        free(Jg);
    }

    // 3. TSP across GPU/AUTO/CPU/HETERO (regular 32-gon) + GPU global fallback
    {
        const uint32_t n = 32u, B = 64u;
        float coords[32 * 2];
        for (uint32_t i = 0u; i < n; i++) {
            double ang = 2.0 * M_PI * (double)i / (double)n;
            coords[2u * i] = (float)cos(ang);
            coords[2u * i + 1u] = (float)sin(ang);
        }
        const double perim = 2.0 * (double)n * sin(M_PI / (double)n);
        id<MTLBuffer> bg = make_shared(dev, coords, sizeof coords);
        id<MTLBuffer> bt = make_shared(dev, NULL, (size_t)B * n * 4u);
        id<MTLBuffer> bl = make_shared(dev, NULL, (size_t)B * 4u);
        id<MTLBuffer> bc = make_shared(dev, NULL, (size_t)B * 4u);
        bm_comb_tsp_desc d = {.n = n, .batch = B, .max_iters = 2000u,
                              .input_kind = BM_COMB_TSP_COORDS_2D,
                              .seed = 42ull, .flags = BM_COMB_TSP_FLAG_OR_OPT1};
        for (int m = 0; m < 4; m++) {
            bm_comb_info info;
            CHECK_OK(bm_gpu_comb_tsp_2opt_f32(
                         ctxs[m], &d, (__bridge void *)bg, NULL,
                         (__bridge void *)bt, (__bridge void *)bl,
                         (__bridge void *)bc, NULL, NULL, &info),
                     mnames[m]);
            audit_tsp_outputs(&d, coords, NULL, (const uint32_t *)bt.contents,
                              (const float *)bl.contents,
                              (const uint32_t *)bc.contents, mnames[m]);
            const float *ls = (const float *)bl.contents;
            CHECK(fabs((double)ls[0] - perim) <= 1e-3 * perim,
                  "HW TSP %s 32-gon len=%.5f exact=%.5f", mnames[m],
                  (double)ls[0], perim);
        }

        // GPU TSP global fallback (N=1040 > 1024)
        const uint32_t nt = 1040u, Bt = 2u;
        float *cg2 = (float *)malloc((size_t)nt * 2u * 4u);
        rng64 rng_t = {15820ull};
        for (uint32_t i = 0u; i < nt * 2u; i++) cg2[i] = (float)rng_u01(&rng_t);
        id<MTLBuffer> bg2 = make_shared(dev, cg2, (size_t)nt * 2u * 4u);
        id<MTLBuffer> bt2 = make_shared(dev, NULL, (size_t)Bt * nt * 4u);
        id<MTLBuffer> bl2 = make_shared(dev, NULL, (size_t)Bt * 4u);
        bm_comb_tsp_desc dtg = {.n = nt, .batch = Bt, .max_iters = 20u,
                                .input_kind = BM_COMB_TSP_COORDS_2D,
                                .seed = 158ull};
        CHECK_OK(bm_gpu_comb_tsp_2opt_f32(cg, &dtg, (__bridge void *)bg2, NULL,
                                          (__bridge void *)bt2,
                                          (__bridge void *)bl2, NULL, NULL,
                                          NULL, NULL),
                 "GPU TSP global fallback");
        audit_tsp_outputs(&dtg, cg2, NULL, (const uint32_t *)bt2.contents,
                          (const float *)bl2.contents, NULL, "GPU TSP global");
        free(cg2);
    }

    // 4. LAP across ALL 3 GPU tiers (simd32/64/128, tg512, lap_global) + HETERO
    {
        const uint32_t tiers[5] = {24u, 48u, 96u, 160u, 520u};
        const uint32_t batches[5] = {64u, 32u, 16u, 4u, 2u};
        rng64 rng = {15808ull};
        for (int ti = 0; ti < 5; ti++) {
            const uint32_t n = tiers[ti], B = batches[ti];
            float *C = (float *)malloc((size_t)B * n * n * 4u);
            for (size_t k = 0u; k < (size_t)B * n * n; k++) C[k] = rng_sym(&rng) * 10.0f;
            id<MTLBuffer> bC = make_shared(dev, C, (size_t)B * n * n * 4u);
            id<MTLBuffer> ba = make_shared(dev, NULL, (size_t)B * n * 4u);
            id<MTLBuffer> bu = make_shared(dev, NULL, (size_t)B * n * 4u);
            id<MTLBuffer> bv = make_shared(dev, NULL, (size_t)B * n * 4u);
            id<MTLBuffer> bt = make_shared(dev, NULL, (size_t)B * 4u);
            bm_comb_lap_desc d = {.n = n, .batch = B};
            const int nmodes = (ti == 0) ? 4 : 1;
            for (int m = 0; m < nmodes; m++) {
                bm_comb_info info;
                CHECK_OK(bm_gpu_comb_lap_f32(
                             ctxs[m], &d, (__bridge void *)bC,
                             (__bridge void *)ba, (__bridge void *)bu,
                             (__bridge void *)bv, (__bridge void *)bt, NULL,
                             &info),
                         "HW LAP");
                audit_lap_outputs(n, B, C, (const uint32_t *)ba.contents,
                                  (const float *)bu.contents,
                                  (const float *)bv.contents,
                                  (const float *)bt.contents, 5e-4, "HW LAP");
            }
            free(C);
        }
    }

    // 5. SAT across TG-SRAM (all 4 modes + all 3 algos) & Global fallback
    {
        const uint32_t N = 100u, M = 400u, R = 64u;
        uint32_t *cp = (uint32_t *)malloc((M + 1u) * 4u);
        int32_t *cl = (int32_t *)malloc((size_t)M * 3u * 4u);
        make_planted_3sat(N, M, 15809ull, cp, cl);
        id<MTLBuffer> bcp = make_shared(dev, cp, (M + 1u) * 4u);
        id<MTLBuffer> bcl = make_shared(dev, cl, (size_t)M * 3u * 4u);
        id<MTLBuffer> ba = make_shared(dev, NULL, (size_t)R * N);
        id<MTLBuffer> bun = make_shared(dev, NULL, (size_t)R * 4u);
        id<MTLBuffer> bfl = make_shared(dev, NULL, (size_t)R * 4u);
        id<MTLBuffer> bba = make_shared(dev, NULL, N);
        id<MTLBuffer> bbu = make_shared(dev, NULL, 4u);
        for (int m = 0; m < 4; m++) {
            bm_comb_sat_desc d = {.n_vars = N, .n_clauses = M, .nnz = M * 3u,
                                  .replicas = R, .max_flips = 20000u,
                                  .mode = (uint32_t)(m % 3), .seed = 158ull};
            bm_comb_info info;
            CHECK_OK(bm_gpu_comb_sat_u32(
                         ctxs[m], &d, (__bridge void *)bcp,
                         (__bridge void *)bcl, (__bridge void *)ba,
                         (__bridge void *)bun, (__bridge void *)bfl,
                         (__bridge void *)bba, (__bridge void *)bbu, NULL,
                         &info),
                     mnames[m]);
            audit_sat_outputs(N, M, R, cp, cl, (const uint8_t *)ba.contents,
                              (const uint32_t *)bun.contents, mnames[m]);
            CHECK(info.converged_count > 0u &&
                      *(const uint32_t *)bbu.contents == 0u,
                  "HW SAT %s failed to solve 3-SAT", mnames[m]);
        }
        free(cp);
        free(cl);

        const uint32_t Ng = 4100u, Mg = 12300u, Rg = 2u;
        uint32_t *cpg = (uint32_t *)malloc((Mg + 1u) * 4u);
        int32_t *clg = (int32_t *)malloc((size_t)Mg * 3u * 4u);
        make_planted_3sat(Ng, Mg, 7777ull, cpg, clg);
        id<MTLBuffer> bcpg = make_shared(dev, cpg, (Mg + 1u) * 4u);
        id<MTLBuffer> bclg = make_shared(dev, clg, (size_t)Mg * 3u * 4u);
        id<MTLBuffer> bag = make_shared(dev, NULL, (size_t)Rg * Ng);
        id<MTLBuffer> bung = make_shared(dev, NULL, (size_t)Rg * 4u);
        bm_comb_sat_desc dg = {.n_vars = Ng, .n_clauses = Mg, .nnz = Mg * 3u,
                               .replicas = Rg, .max_flips = 500u,
                               .mode = BM_COMB_SAT_PROBSAT_POLY, .seed = 1ull};
        CHECK_OK(bm_gpu_comb_sat_u32(
                     cg, &dg, (__bridge void *)bcpg, (__bridge void *)bclg,
                     (__bridge void *)bag, (__bridge void *)bung, NULL, NULL,
                     NULL, NULL, NULL),
                 "GPU SAT global fallback");
        audit_sat_outputs(Ng, Mg, Rg, cpg, clg, (const uint8_t *)bag.contents,
                          (const uint32_t *)bung.contents, "GPU SAT global");
        free(cpg);
        free(clg);
    }

    // 6. MaxFlow across GPU/AUTO/CPU/HETERO + deep chain V=350 (> 256 BFS!)
    {
        const uint32_t V = 350u, E = 349u;
        uint32_t *rp = (uint32_t *)malloc((V + 1u) * 4u);
        uint32_t *ci = (uint32_t *)malloc(E * 4u);
        float *cap = (float *)malloc(E * 4u);
        for (uint32_t u = 0u; u < E; u++) {
            rp[u] = u;
            ci[u] = u + 1u;
            cap[u] = (u == 211u) ? 1.75f : (5.0f + (float)(u % 5u));
        }
        rp[E] = E;
        rp[V] = E;
        id<MTLBuffer> brp = make_shared(dev, rp, (V + 1u) * 4u);
        id<MTLBuffer> bci = make_shared(dev, ci, E * 4u);
        id<MTLBuffer> bcp = make_shared(dev, cap, E * 4u);
        id<MTLBuffer> bfl = make_shared(dev, NULL, E * 4u);
        id<MTLBuffer> bmf = make_shared(dev, NULL, 4u);
        id<MTLBuffer> bcm = make_shared(dev, NULL, V);
        bm_comb_maxflow_desc d = {.n_verts = V, .n_edges = E, .batch = 1u,
                                  .source = 0u, .sink = V - 1u};
        CHECK_OK(bm_gpu_comb_maxflow_f32(
                     cg, &d, (__bridge void *)brp, (__bridge void *)bci,
                     (__bridge void *)bcp, (__bridge void *)bfl,
                     (__bridge void *)bmf, (__bridge void *)bcm, NULL, NULL),
                 "GPU MF chain V=350");
        audit_maxflow_outputs(&d, rp, ci, cap, (const float *)bfl.contents,
                              (const float *)bmf.contents,
                              (const uint8_t *)bcm.contents, 1, "GPU MF ch350");
        free(rp);
        free(ci);
        free(cap);

        csr_graph g = make_grid_graph(16u, 16u, 1.0f, 15810ull);
        const uint32_t B = 64u;
        float *caps = (float *)malloc((size_t)B * g.E * 4u);
        rng64 rng = {1010ull};
        for (size_t k = 0u; k < (size_t)B * g.E; k++) {
            caps[k] = 0.1f + (float)rng_u01(&rng);
        }
        id<MTLBuffer> grp = make_shared(dev, g.rp, (g.V + 1u) * 4u);
        id<MTLBuffer> gci = make_shared(dev, g.ci, g.E * 4u);
        id<MTLBuffer> gcp = make_shared(dev, caps, (size_t)B * g.E * 4u);
        id<MTLBuffer> gfl = make_shared(dev, NULL, (size_t)B * g.E * 4u);
        id<MTLBuffer> gmf = make_shared(dev, NULL, (size_t)B * 4u);
        id<MTLBuffer> gcm = make_shared(dev, NULL, (size_t)B * g.V);
        bm_comb_maxflow_desc dg = {.n_verts = g.V, .n_edges = g.E, .batch = B,
                                   .source = 0u, .sink = g.V - 1u};
        for (int m = 0; m < 4; m++) {
            bm_comb_info info;
            CHECK_OK(bm_gpu_comb_maxflow_f32(
                         ctxs[m], &dg, (__bridge void *)grp,
                         (__bridge void *)gci, (__bridge void *)gcp,
                         (__bridge void *)gfl, (__bridge void *)gmf,
                         (__bridge void *)gcm, NULL, &info),
                     mnames[m]);
            audit_maxflow_outputs(&dg, g.rp, g.ci, caps,
                                  (const float *)gfl.contents,
                                  (const float *)gmf.contents,
                                  (const uint8_t *)gcm.contents, m == 0,
                                  mnames[m]);
        }
        free(caps);
        free_graph(&g);
    }

    // 7. AUTO routes this 64x64 grid to the CPU engine (V=4096, E=16128,
    //    capacities within 22x) while B*(V+E)*32 is past 500000, so the
    //    routed output must be the CPU solver's, bit for bit.
    {
        csr_graph a = make_grid_graph(64u, 64u, 1.0f, 15812ull);
        float *fl_cpu = (float *)malloc(a.E * 4u);
        float *fl_auto = (float *)malloc(a.E * 4u);
        float mf_cpu[1], mf_auto[1];
        uint8_t *cm_cpu = (uint8_t *)malloc(a.V);
        uint8_t *cm_auto = (uint8_t *)malloc(a.V);
        bm_comb_maxflow_desc d = {.n_verts = a.V, .n_edges = a.E, .batch = 1u,
                                  .source = 0u, .sink = a.V - 1u};
        CHECK_OK(bm_cpu_comb_maxflow_f32(&d, a.rp, a.ci, a.cap, fl_cpu, mf_cpu,
                                         cm_cpu, NULL, NULL),
                 "MF cpu 64x64");
        id<MTLBuffer> arp = make_shared(dev, a.rp, (a.V + 1u) * 4u);
        id<MTLBuffer> aci = make_shared(dev, a.ci, a.E * 4u);
        id<MTLBuffer> acp = make_shared(dev, a.cap, a.E * 4u);
        id<MTLBuffer> afl = make_shared(dev, NULL, a.E * 4u);
        id<MTLBuffer> amf = make_shared(dev, NULL, 4u);
        id<MTLBuffer> acm = make_shared(dev, NULL, a.V);
        bm_comb_info info;
        CHECK_OK(bm_gpu_comb_maxflow_f32(ca, &d, (__bridge void *)arp,
                                         (__bridge void *)aci,
                                         (__bridge void *)acp,
                                         (__bridge void *)afl,
                                         (__bridge void *)amf,
                                         (__bridge void *)acm, NULL, &info),
                 "MF AUTO 64x64");
        CHECK(info.cpu_items == 1u && info.gpu_items == 0u,
              "AUTO must run this graph on the CPU engine (cpu_items=%llu "
              "gpu_items=%llu)",
              (unsigned long long)info.cpu_items,
              (unsigned long long)info.gpu_items);
        memcpy(fl_auto, afl.contents, a.E * 4u);
        memcpy(mf_auto, amf.contents, 4u);
        memcpy(cm_auto, acm.contents, a.V);
        CHECK(memcmp(fl_cpu, fl_auto, a.E * 4u) == 0,
              "AUTO flow must match the CPU engine on a CPU-routed graph");
        CHECK(memcmp(mf_cpu, mf_auto, 4u) == 0,
              "AUTO max flow %.9g must match the CPU engine's %.9g",
              (double)mf_auto[0], (double)mf_cpu[0]);
        CHECK(memcmp(cm_cpu, cm_auto, a.V) == 0,
              "AUTO cut must match the CPU engine's on a CPU-routed graph");
        audit_maxflow_outputs(&d, a.rp, a.ci, a.cap, fl_auto, mf_auto, cm_auto,
                              1, "MF AUTO 64x64");
        free(fl_cpu);
        free(fl_auto);
        free(cm_cpu);
        free(cm_auto);
        free_graph(&a);
    }

    // 8. AUTO keeps a local-arc mesh on the CPU past the V=32768 cut: this
    //    192x192 8-connected cut grid has V=36866, E=301k and every arc next
    //    to its source vertex, so the GPU's one-wavefront-per-step cost loses
    //    to the CPU at every size measured. The output must be the CPU
    //    solver's, bit for bit.
    {
        csr_graph a = make_mesh8_graph(192u, 15820ull);
        float *fl_cpu = (float *)malloc(a.E * 4u);
        float *fl_auto = (float *)malloc(a.E * 4u);
        float mf_cpu[1], mf_auto[1];
        uint8_t *cm_cpu = (uint8_t *)malloc(a.V);
        uint8_t *cm_auto = (uint8_t *)malloc(a.V);
        bm_comb_maxflow_desc d = {.n_verts = a.V, .n_edges = a.E, .batch = 1u,
                                  .source = 0u, .sink = a.V - 1u};
        CHECK_OK(bm_cpu_comb_maxflow_f32(&d, a.rp, a.ci, a.cap, fl_cpu, mf_cpu,
                                         cm_cpu, NULL, NULL),
                 "MF cpu mesh8 192");
        id<MTLBuffer> arp = make_shared(dev, a.rp, (a.V + 1u) * 4u);
        id<MTLBuffer> aci = make_shared(dev, a.ci, a.E * 4u);
        id<MTLBuffer> acp = make_shared(dev, a.cap, a.E * 4u);
        id<MTLBuffer> afl = make_shared(dev, NULL, a.E * 4u);
        id<MTLBuffer> amf = make_shared(dev, NULL, 4u);
        id<MTLBuffer> acm = make_shared(dev, NULL, a.V);
        bm_comb_info info;
        CHECK_OK(bm_gpu_comb_maxflow_f32(ca, &d, (__bridge void *)arp,
                                         (__bridge void *)aci,
                                         (__bridge void *)acp,
                                         (__bridge void *)afl,
                                         (__bridge void *)amf,
                                         (__bridge void *)acm, NULL, &info),
                 "MF AUTO mesh8 192");
        CHECK(info.cpu_items == 1u && info.gpu_items == 0u,
              "AUTO must keep a local-arc mesh on the CPU engine "
              "(cpu_items=%llu gpu_items=%llu)",
              (unsigned long long)info.cpu_items,
              (unsigned long long)info.gpu_items);
        memcpy(fl_auto, afl.contents, a.E * 4u);
        memcpy(mf_auto, amf.contents, 4u);
        memcpy(cm_auto, acm.contents, a.V);
        CHECK(memcmp(fl_cpu, fl_auto, a.E * 4u) == 0,
              "AUTO flow must match the CPU engine on a mesh");
        CHECK(memcmp(mf_cpu, mf_auto, 4u) == 0,
              "AUTO max flow %.9g must match the CPU engine's %.9g",
              (double)mf_auto[0], (double)mf_cpu[0]);
        CHECK(memcmp(cm_cpu, cm_auto, a.V) == 0,
              "AUTO cut must match the CPU engine's on a mesh");
        audit_maxflow_outputs(&d, a.rp, a.ci, a.cap, fl_auto, mf_auto, cm_auto,
                              1, "MF AUTO mesh8 192");
        free(fl_cpu);
        free(fl_auto);
        free(cm_cpu);
        free(cm_auto);
        free_graph(&a);
    }

    bm_gpu_comb_free(cg);
    bm_gpu_comb_free(ca);
    bm_gpu_comb_free(cc);
    bm_gpu_comb_free(ch);
}

// ---------------------------------------------------------------------------
// LAP above the threadgroup-SRAM tier (N > 512, the lap_global kernel) on
// tie-heavy cost matrices: the greedy initial matching must reach the same
// optimum as the CPU engine, which is what keeps N augmenting paths off the
// tie case where every reduced cost is zero.
// ---------------------------------------------------------------------------

#define LAP_TIE_EQUAL 0
#define LAP_TIE_IDENT 1
#define LAP_TIE_INTS 2

static void lap_tie_fill(uint32_t n, uint32_t B, float *C, int kind, rng64 *rng)
{
    for (uint32_t b = 0u; b < B; b++) {
        float *M = C + (size_t)b * n * n;
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = 0u; j < n; j++) {
                if (kind == LAP_TIE_EQUAL) {
                    M[(size_t)i * n + j] = 1.0f;
                } else if (kind == LAP_TIE_IDENT) {
                    M[(size_t)i * n + j] = (i == j) ? 0.0f : (float)(1.0 + rng_u01(rng));
                } else {
                    M[(size_t)i * n + j] = (float)(rng_u64(rng) % 8ull);
                }
            }
        }
    }
}

static void test_hw_lap_tie_shapes(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_comb *cg = create_ctx(dev, q, BM_COMB_GPU, "lap tie GPU");
    if (!cg) return;
    const uint32_t ns[3] = {513u, 1024u, 2048u};
    const int kinds[3] = {LAP_TIE_EQUAL, LAP_TIE_IDENT, LAP_TIE_INTS};
    const char *knames[3] = {"equal", "identity", "int-ties"};
    for (int ki = 0; ki < 3; ki++) {
        for (int ni = 0; ni < 3; ni++) {
            const uint32_t n = ns[ni], B = 1u;
            const size_t nn = (size_t)B * n * n;
            float *C = (float *)malloc(nn * 4u);
            uint32_t *ac = (uint32_t *)malloc((size_t)B * n * 4u);
            float *uc = (float *)malloc((size_t)B * n * 4u);
            float *vc = (float *)malloc((size_t)B * n * 4u);
            float *tc = (float *)malloc((size_t)B * 4u);
            rng64 rng = {7001ull + (uint64_t)n + 131ull * (uint64_t)ki};
            lap_tie_fill(n, B, C, kinds[ki], &rng);
            bm_comb_lap_desc d = {.n = n, .batch = B};
            CHECK_OK(bm_cpu_comb_lap_f32(&d, C, ac, uc, vc, tc, NULL, NULL),
                     "lap tie CPU");

            id<MTLBuffer> bC = make_shared(dev, C, nn * 4u);
            id<MTLBuffer> ba = make_shared(dev, NULL, (size_t)B * n * 4u);
            id<MTLBuffer> bu = make_shared(dev, NULL, (size_t)B * n * 4u);
            id<MTLBuffer> bv = make_shared(dev, NULL, (size_t)B * n * 4u);
            id<MTLBuffer> bt = make_shared(dev, NULL, (size_t)B * 4u);
            CHECK_OK(bm_gpu_comb_lap_f32(cg, &d, (__bridge void *)bC,
                                         (__bridge void *)ba, (__bridge void *)bu,
                                         (__bridge void *)bv, (__bridge void *)bt,
                                         NULL, NULL),
                     "lap tie GPU");
            const float *tg = (const float *)bt.contents;
            for (uint32_t b = 0u; b < B; b++) {
                const double den = fmax(fabs((double)tc[b]), 1.0);
                CHECK(fabs((double)tg[b] - (double)tc[b]) <= 1e-5 * den,
                      "LAP %s N=%u batch %u total gpu=%.9g cpu=%.9g", knames[ki], n,
                      b, (double)tg[b], (double)tc[b]);
            }
            audit_lap_outputs(n, B, C, (const uint32_t *)ba.contents,
                              (const float *)bu.contents, (const float *)bv.contents,
                              (const float *)bt.contents, 5e-4, "lap tie");
            for (uint32_t b = 0u; b < B; b++) {
                if (kinds[ki] == LAP_TIE_EQUAL) {
                    CHECK(fabs((double)tc[b] - (double)n) <= 1e-3 * (double)n,
                          "equal N=%u CPU total %.9g != N", n, (double)tc[b]);
                } else if (kinds[ki] == LAP_TIE_IDENT) {
                    CHECK(fabs((double)tc[b]) <= 1e-6,
                          "identity N=%u CPU total %.9g != 0", n, (double)tc[b]);
                }
            }
            free(C); free(ac); free(uc); free(vc); free(tc);
        }
    }
    bm_gpu_comb_free(cg);
}

// ---------------------------------------------------------------------------
// AUTO must pick the measured LAP winner: the GPU runs one threadgroup per
// instance, so it pays off at high batch rather than at large n.
// ---------------------------------------------------------------------------

static void test_hw_lap_auto_route(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_comb *ca = create_ctx(dev, q, BM_COMB_AUTO, "lap AUTO");
    if (!ca) return;
    // n, batch, expect the CPU. Measured on this device: at batch 1 the CPU
    // wins by 1.2x-2.0x at every n; from batch*n = 16384 up the GPU wins, by
    // 1.8x at 256x128 and 2.7x at 512x64.
    const uint32_t cases[5][2] = {{256u, 1u}, {1024u, 1u}, {2048u, 1u},
                                  {256u, 128u}, {512u, 64u}};
    const int expect_cpu[5] = {1, 1, 1, 0, 0};
    rng64 rng = {90210ull};
    for (int c = 0; c < 5; c++) {
        const uint32_t n = cases[c][0], B = cases[c][1];
        const size_t nn = (size_t)n * n;
        float *C = (float *)malloc((size_t)B * nn * 4u);
        for (size_t k = 0u; k < (size_t)B * nn; k++) C[k] = (float)rng_u01(&rng);
        id<MTLBuffer> bC = make_shared(dev, C, (size_t)B * nn * 4u);
        id<MTLBuffer> ba = make_shared(dev, NULL, (size_t)B * n * 4u);
        id<MTLBuffer> bu = make_shared(dev, NULL, (size_t)B * n * 4u);
        id<MTLBuffer> bv = make_shared(dev, NULL, (size_t)B * n * 4u);
        id<MTLBuffer> bt = make_shared(dev, NULL, (size_t)B * 4u);
        bm_comb_lap_desc d = {.n = n, .batch = B};
        bm_comb_info info;
        memset(&info, 0, sizeof info);
        CHECK_OK(bm_gpu_comb_lap_f32(ca, &d, (__bridge void *)bC,
                                     (__bridge void *)ba, (__bridge void *)bu,
                                     (__bridge void *)bv, (__bridge void *)bt, NULL,
                                     &info),
                 "AUTO LAP route");
        if (expect_cpu[c]) {
            CHECK(info.cpu_items == (uint64_t)B && info.gpu_items == 0ull,
                  "AUTO sent LAP N=%u batch=%u, a CPU-winning row, to the GPU "
                  "(cpu_items=%llu gpu_items=%llu)",
                  n, B, (unsigned long long)info.cpu_items,
                  (unsigned long long)info.gpu_items);
        } else {
            CHECK(info.gpu_items == (uint64_t)B && info.cpu_items == 0ull,
                  "AUTO kept LAP N=%u batch=%u, a GPU-winning row, on the CPU "
                  "(cpu_items=%llu gpu_items=%llu)",
                  n, B, (unsigned long long)info.cpu_items,
                  (unsigned long long)info.gpu_items);
        }
        audit_lap_outputs(n, B, C, (const uint32_t *)ba.contents,
                          (const float *)bu.contents, (const float *)bv.contents,
                          (const float *)bt.contents, 5e-4, "AUTO LAP");
        free(C);
    }
    bm_gpu_comb_free(ca);
}

// ---------------------------------------------------------------------------
// Extreme scale 1e-35f & 1e35f GPU + summary tests
// ---------------------------------------------------------------------------

static void test_hw_extreme_scales(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_comb *cg = create_ctx(dev, q, BM_COMB_GPU, "extreme GPU");
    if (!cg) return;

    const float scales[2] = {1e-35f, 1e35f};
    rng64 rng = {15811ull};
    for (int sc = 0; sc < 2; sc++) {
        const uint32_t n = 32u, R = 16u;
        float J[32 * 32], h[32];
        fill_sym_ising(n, J, h, scales[sc], 3001ull + (uint64_t)sc);
        id<MTLBuffer> bJ = make_shared(dev, J, sizeof J);
        id<MTLBuffer> bh = make_shared(dev, h, sizeof h);
        id<MTLBuffer> bsp = make_shared(dev, NULL, R * n);
        id<MTLBuffer> ben = make_shared(dev, NULL, R * 4u);
        bm_comb_sb_desc dsb = {.n = n, .replicas = R, .steps = 40u,
                               .variant = BM_COMB_SB_BALLISTIC, .dt = 0.7f,
                               .a0 = 1.0f, .seed = 1ull};
        bm_comb_info info;
        CHECK_OK(bm_gpu_comb_sb_f32(cg, &dsb, (__bridge void *)bJ,
                                    (__bridge void *)bh, (__bridge void *)bsp,
                                    (__bridge void *)ben, NULL, NULL, NULL,
                                    &info),
                 "GPU SB extreme");
        audit_ising_outputs(n, R, J, h, (const int8_t *)bsp.contents,
                            (const float *)ben.contents, 1e-4, "GPU SB ext");
        CHECK(isfinite(info.output_rms) && info.output_rms > 0.0 &&
                  isfinite(info.output_peak) && isfinite(info.best_value),
              "GPU SB ext summary rms=%.3e peak=%.3e", info.output_rms,
              info.output_peak);

        float b_lo = (sc == 0) ? 1e34f : 1e-36f;
        bm_comb_pt_desc dpt = {.n = n, .replicas = 8u, .sweeps = 32u,
                               .swap_interval = 4u, .beta_min = b_lo,
                               .beta_max = b_lo * 4.0f, .seed = 2ull};
        CHECK_OK(bm_gpu_comb_pt_f32(cg, &dpt, (__bridge void *)bJ,
                                    (__bridge void *)bh, NULL,
                                    (__bridge void *)bsp, (__bridge void *)ben,
                                    NULL, NULL, NULL, NULL, &info),
                 "GPU PT extreme");
        audit_ising_outputs(n, 8u, J, h, (const int8_t *)bsp.contents,
                            (const float *)ben.contents, 1e-4, "GPU PT ext");
        CHECK(isfinite(info.output_rms) && info.output_rms > 0.0,
              "GPU PT ext summary");

        float c2[24 * 2];
        for (uint32_t i = 0u; i < 48u; i++) {
            c2[i] = (0.1f + (float)rng_u01(&rng)) * scales[sc];
        }
        id<MTLBuffer> bg = make_shared(dev, c2, sizeof c2);
        id<MTLBuffer> bt = make_shared(dev, NULL, 4u * 24u * 4u);
        id<MTLBuffer> bl = make_shared(dev, NULL, 4u * 4u);
        bm_comb_tsp_desc dt = {.n = 24u, .batch = 4u, .max_iters = 200u,
                               .input_kind = BM_COMB_TSP_COORDS_2D, .seed = 3ull};
        CHECK_OK(bm_gpu_comb_tsp_2opt_f32(cg, &dt, (__bridge void *)bg, NULL,
                                          (__bridge void *)bt,
                                          (__bridge void *)bl, NULL, NULL, NULL,
                                          &info),
                 "GPU TSP extreme");
        audit_tsp_outputs(&dt, c2, NULL, (const uint32_t *)bt.contents,
                          (const float *)bl.contents, NULL, "GPU TSP ext");
        CHECK(isfinite(info.output_rms) && info.output_rms > 0.0,
              "GPU TSP ext summary");

        float C[4 * 24 * 24];
        for (size_t k = 0u; k < 4u * 24u * 24u; k++) C[k] = rng_sym(&rng) * scales[sc];
        id<MTLBuffer> bC = make_shared(dev, C, sizeof C);
        id<MTLBuffer> ba = make_shared(dev, NULL, 4u * 24u * 4u);
        id<MTLBuffer> bu = make_shared(dev, NULL, 4u * 24u * 4u);
        id<MTLBuffer> bv = make_shared(dev, NULL, 4u * 24u * 4u);
        id<MTLBuffer> btot = make_shared(dev, NULL, 4u * 4u);
        bm_comb_lap_desc dl = {.n = 24u, .batch = 4u};
        CHECK_OK(bm_gpu_comb_lap_f32(cg, &dl, (__bridge void *)bC,
                                     (__bridge void *)ba, (__bridge void *)bu,
                                     (__bridge void *)bv, (__bridge void *)btot,
                                     NULL, &info),
                 "GPU LAP extreme");
        audit_lap_outputs(24u, 4u, C, (const uint32_t *)ba.contents,
                          (const float *)bu.contents, (const float *)bv.contents,
                          (const float *)btot.contents, 5e-4, "GPU LAP ext");
        CHECK(isfinite(info.output_rms) && info.output_rms > 0.0,
              "GPU LAP ext summary");

        csr_graph g = make_grid_graph(8u, 8u, scales[sc], 4000ull + (uint64_t)sc);
        id<MTLBuffer> brp = make_shared(dev, g.rp, (g.V + 1u) * 4u);
        id<MTLBuffer> bci = make_shared(dev, g.ci, g.E * 4u);
        id<MTLBuffer> bcp = make_shared(dev, g.cap, g.E * 4u);
        id<MTLBuffer> bfl = make_shared(dev, NULL, g.E * 4u);
        id<MTLBuffer> bmf = make_shared(dev, NULL, 4u);
        id<MTLBuffer> bcm = make_shared(dev, NULL, g.V);
        bm_comb_maxflow_desc dmf = {.n_verts = g.V, .n_edges = g.E, .batch = 1u,
                                    .source = 0u, .sink = g.V - 1u};
        CHECK_OK(bm_gpu_comb_maxflow_f32(
                     cg, &dmf, (__bridge void *)brp, (__bridge void *)bci,
                     (__bridge void *)bcp, (__bridge void *)bfl,
                     (__bridge void *)bmf, (__bridge void *)bcm, NULL, &info),
                 "GPU MF extreme");
        audit_maxflow_outputs(&dmf, g.rp, g.ci, g.cap,
                              (const float *)bfl.contents,
                              (const float *)bmf.contents,
                              (const uint8_t *)bcm.contents, 1, "GPU MF ext");
        CHECK(isfinite(info.output_rms) && info.output_rms > 0.0,
              "GPU MF ext summary");
        free_graph(&g);
    }
    bm_gpu_comb_free(cg);
}

// ---------------------------------------------------------------------------
// Strict MTLStorageModePrivate matrix on ALL 6 operations
// ---------------------------------------------------------------------------

static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_comb *cg = create_ctx(dev, q, BM_COMB_GPU, "priv GPU");
    bm_gpu_comb *ca = create_ctx(dev, q, BM_COMB_AUTO, "priv AUTO");
    bm_gpu_comb *cc = create_ctx(dev, q, BM_COMB_CPU, "priv CPU");
    bm_gpu_comb *ch = create_ctx(dev, q, BM_COMB_HETERO, "priv HETERO");
    if (!cg || !ca || !cc || !ch) return;

    // 1. SB private
    {
        float J[16 * 16], h[16], en[16];
        int8_t sp[16 * 16];
        fill_sym_ising(16u, J, h, 0.5f, 501ull);
        id<MTLBuffer> pJ = make_private(dev, q, J, sizeof J);
        id<MTLBuffer> ph = make_private(dev, q, h, sizeof h);
        id<MTLBuffer> psp = make_private(dev, q, NULL, sizeof sp);
        id<MTLBuffer> pen = make_private(dev, q, NULL, sizeof en);
        bm_comb_sb_desc d = {.n = 16u, .replicas = 16u, .steps = 40u,
                             .dt = 0.7f, .a0 = 1.0f, .seed = 1ull};
        CHECK(bm_gpu_comb_sb_f32(cc, &d, (__bridge void *)pJ, (__bridge void *)ph,
                                 (__bridge void *)psp, (__bridge void *)pen,
                                 NULL, NULL, NULL, NULL) == BM_ERR_ARG,
              "SB private CPU rejects");
        CHECK(bm_gpu_comb_sb_f32(ch, &d, (__bridge void *)pJ, (__bridge void *)ph,
                                 (__bridge void *)psp, (__bridge void *)pen,
                                 NULL, NULL, NULL, NULL) == BM_ERR_ARG,
              "SB private HETERO rejects");
        bm_comb_info info;
        CHECK_OK(bm_gpu_comb_sb_f32(cg, &d, (__bridge void *)pJ, (__bridge void *)ph,
                                    (__bridge void *)psp, (__bridge void *)pen,
                                    NULL, NULL, NULL, &info),
                 "SB private GPU");
        read_private(dev, q, psp, sp, sizeof sp);
        read_private(dev, q, pen, en, sizeof en);
        audit_ising_outputs(16u, 16u, J, h, sp, en, 1e-4, "SB priv GPU");
        CHECK_OK(bm_gpu_comb_sb_f32(ca, &d, (__bridge void *)pJ, (__bridge void *)ph,
                                    (__bridge void *)psp, (__bridge void *)pen,
                                    NULL, NULL, NULL, &info),
                 "SB private AUTO");
    }

    // 2. PT private
    {
        float J[16 * 16], h[16], en[8];
        int8_t sp[8 * 16];
        fill_sym_ising(16u, J, h, 0.3f, 502ull);
        id<MTLBuffer> pJ = make_private(dev, q, J, sizeof J);
        id<MTLBuffer> ph = make_private(dev, q, h, sizeof h);
        id<MTLBuffer> psp = make_private(dev, q, NULL, sizeof sp);
        id<MTLBuffer> pen = make_private(dev, q, NULL, sizeof en);
        bm_comb_pt_desc d = {.n = 16u, .replicas = 8u, .sweeps = 32u,
                             .swap_interval = 4u, .beta_min = 0.2f,
                             .beta_max = 1.2f, .seed = 2ull};
        CHECK(bm_gpu_comb_pt_f32(cc, &d, (__bridge void *)pJ, (__bridge void *)ph,
                                 NULL, (__bridge void *)psp, (__bridge void *)pen,
                                 NULL, NULL, NULL, NULL, NULL) == BM_ERR_ARG,
              "PT private CPU rejects");
        CHECK(bm_gpu_comb_pt_f32(ch, &d, (__bridge void *)pJ, (__bridge void *)ph,
                                 NULL, (__bridge void *)psp, (__bridge void *)pen,
                                 NULL, NULL, NULL, NULL, NULL) == BM_ERR_ARG,
              "PT private HETERO rejects");
        CHECK_OK(bm_gpu_comb_pt_f32(cg, &d, (__bridge void *)pJ, (__bridge void *)ph,
                                    NULL, (__bridge void *)psp, (__bridge void *)pen,
                                    NULL, NULL, NULL, NULL, NULL),
                 "PT private GPU");
        read_private(dev, q, psp, sp, sizeof sp);
        read_private(dev, q, pen, en, sizeof en);
        audit_ising_outputs(16u, 8u, J, h, sp, en, 1e-4, "PT priv GPU");
        CHECK_OK(bm_gpu_comb_pt_f32(ca, &d, (__bridge void *)pJ, (__bridge void *)ph,
                                    NULL, (__bridge void *)psp, (__bridge void *)pen,
                                    NULL, NULL, NULL, NULL, NULL),
                 "PT private AUTO");
    }

    // 3. TSP private
    {
        float c2[16 * 2];
        for (uint32_t i = 0u; i < 16u; i++) {
            double ang = 2.0 * M_PI * (double)i / 16.0;
            c2[2u * i] = (float)cos(ang);
            c2[2u * i + 1u] = (float)sin(ang);
        }
        uint32_t t[4 * 16];
        float l[4];
        id<MTLBuffer> pg = make_private(dev, q, c2, sizeof c2);
        id<MTLBuffer> pt = make_private(dev, q, NULL, sizeof t);
        id<MTLBuffer> pl = make_private(dev, q, NULL, sizeof l);
        bm_comb_tsp_desc d = {.n = 16u, .batch = 4u, .max_iters = 200u,
                              .input_kind = BM_COMB_TSP_COORDS_2D, .seed = 3ull};
        CHECK(bm_gpu_comb_tsp_2opt_f32(cc, &d, (__bridge void *)pg, NULL,
                                       (__bridge void *)pt, (__bridge void *)pl,
                                       NULL, NULL, NULL, NULL) == BM_ERR_ARG,
              "TSP private CPU rejects");
        CHECK(bm_gpu_comb_tsp_2opt_f32(ch, &d, (__bridge void *)pg, NULL,
                                       (__bridge void *)pt, (__bridge void *)pl,
                                       NULL, NULL, NULL, NULL) == BM_ERR_ARG,
              "TSP private HETERO rejects");
        CHECK_OK(bm_gpu_comb_tsp_2opt_f32(cg, &d, (__bridge void *)pg, NULL,
                                          (__bridge void *)pt, (__bridge void *)pl,
                                          NULL, NULL, NULL, NULL),
                 "TSP private GPU");
        read_private(dev, q, pt, t, sizeof t);
        read_private(dev, q, pl, l, sizeof l);
        audit_tsp_outputs(&d, c2, NULL, t, l, NULL, "TSP priv GPU");
        CHECK_OK(bm_gpu_comb_tsp_2opt_f32(ca, &d, (__bridge void *)pg, NULL,
                                          (__bridge void *)pt, (__bridge void *)pl,
                                          NULL, NULL, NULL, NULL),
                 "TSP private AUTO");
    }

    // 4. LAP private
    {
        float C[4 * 16 * 16], u[4 * 16], v[4 * 16], tot[4];
        uint32_t asg[4 * 16];
        rng64 rng = {504ull};
        for (size_t k = 0u; k < 4u * 256u; k++) C[k] = rng_sym(&rng);
        id<MTLBuffer> pC = make_private(dev, q, C, sizeof C);
        id<MTLBuffer> pa = make_private(dev, q, NULL, sizeof asg);
        id<MTLBuffer> pu = make_private(dev, q, NULL, sizeof u);
        id<MTLBuffer> pv = make_private(dev, q, NULL, sizeof v);
        id<MTLBuffer> pt = make_private(dev, q, NULL, sizeof tot);
        bm_comb_lap_desc d = {.n = 16u, .batch = 4u};
        CHECK(bm_gpu_comb_lap_f32(cc, &d, (__bridge void *)pC, (__bridge void *)pa,
                                  (__bridge void *)pu, (__bridge void *)pv,
                                  (__bridge void *)pt, NULL, NULL) == BM_ERR_ARG,
              "LAP private CPU rejects");
        CHECK(bm_gpu_comb_lap_f32(ch, &d, (__bridge void *)pC, (__bridge void *)pa,
                                  (__bridge void *)pu, (__bridge void *)pv,
                                  (__bridge void *)pt, NULL, NULL) == BM_ERR_ARG,
              "LAP private HETERO rejects");
        CHECK_OK(bm_gpu_comb_lap_f32(cg, &d, (__bridge void *)pC, (__bridge void *)pa,
                                     (__bridge void *)pu, (__bridge void *)pv,
                                     (__bridge void *)pt, NULL, NULL),
                 "LAP private GPU");
        read_private(dev, q, pa, asg, sizeof asg);
        read_private(dev, q, pu, u, sizeof u);
        read_private(dev, q, pv, v, sizeof v);
        read_private(dev, q, pt, tot, sizeof tot);
        audit_lap_outputs(16u, 4u, C, asg, u, v, tot, 5e-4, "LAP priv GPU");
        CHECK_OK(bm_gpu_comb_lap_f32(ca, &d, (__bridge void *)pC, (__bridge void *)pa,
                                     (__bridge void *)pu, (__bridge void *)pv,
                                     (__bridge void *)pt, NULL, NULL),
                 "LAP private AUTO");
    }

    // 5. SAT private (CSR occurrence tables built on GPU!)
    {
        uint32_t cp[121];
        int32_t cl[360];
        make_planted_3sat(30u, 120u, 505ull, cp, cl);
        uint8_t asg[8 * 30];
        uint32_t un[8];
        id<MTLBuffer> pcp = make_private(dev, q, cp, sizeof cp);
        id<MTLBuffer> pcl = make_private(dev, q, cl, sizeof cl);
        id<MTLBuffer> pa = make_private(dev, q, NULL, sizeof asg);
        id<MTLBuffer> pun = make_private(dev, q, NULL, sizeof un);
        bm_comb_sat_desc d = {.n_vars = 30u, .n_clauses = 120u, .nnz = 360u,
                              .replicas = 8u, .max_flips = 5000u, .seed = 5ull};
        CHECK(bm_gpu_comb_sat_u32(cc, &d, (__bridge void *)pcp, (__bridge void *)pcl,
                                  (__bridge void *)pa, (__bridge void *)pun,
                                  NULL, NULL, NULL, NULL, NULL) == BM_ERR_ARG,
              "SAT private CPU rejects");
        CHECK(bm_gpu_comb_sat_u32(ch, &d, (__bridge void *)pcp, (__bridge void *)pcl,
                                  (__bridge void *)pa, (__bridge void *)pun,
                                  NULL, NULL, NULL, NULL, NULL) == BM_ERR_ARG,
              "SAT private HETERO rejects");
        CHECK_OK(bm_gpu_comb_sat_u32(cg, &d, (__bridge void *)pcp, (__bridge void *)pcl,
                                     (__bridge void *)pa, (__bridge void *)pun,
                                     NULL, NULL, NULL, NULL, NULL),
                 "SAT private GPU");
        read_private(dev, q, pa, asg, sizeof asg);
        read_private(dev, q, pun, un, sizeof un);
        audit_sat_outputs(30u, 120u, 8u, cp, cl, asg, un, "SAT priv GPU");
        CHECK_OK(bm_gpu_comb_sat_u32(ca, &d, (__bridge void *)pcp, (__bridge void *)pcl,
                                     (__bridge void *)pa, (__bridge void *)pun,
                                     NULL, NULL, NULL, NULL, NULL),
                 "SAT private AUTO");
    }

    // 6. MaxFlow private (CSR residual graph built on GPU!)
    {
        csr_graph g = make_grid_graph(6u, 6u, 1.0f, 506ull);
        float *fl = (float *)malloc(g.E * 4u);
        uint8_t *cm = (uint8_t *)malloc(g.V);
        float mf[1];
        id<MTLBuffer> prp = make_private(dev, q, g.rp, (g.V + 1u) * 4u);
        id<MTLBuffer> pci = make_private(dev, q, g.ci, g.E * 4u);
        id<MTLBuffer> pcp = make_private(dev, q, g.cap, g.E * 4u);
        id<MTLBuffer> pfl = make_private(dev, q, NULL, g.E * 4u);
        id<MTLBuffer> pmf = make_private(dev, q, NULL, 4u);
        id<MTLBuffer> pcm = make_private(dev, q, NULL, g.V);
        bm_comb_maxflow_desc d = {.n_verts = g.V, .n_edges = g.E, .batch = 1u,
                                  .source = 0u, .sink = g.V - 1u};
        CHECK(bm_gpu_comb_maxflow_f32(cc, &d, (__bridge void *)prp, (__bridge void *)pci,
                                      (__bridge void *)pcp, (__bridge void *)pfl,
                                      (__bridge void *)pmf, (__bridge void *)pcm,
                                      NULL, NULL) == BM_ERR_ARG,
              "MF private CPU rejects");
        CHECK(bm_gpu_comb_maxflow_f32(ch, &d, (__bridge void *)prp, (__bridge void *)pci,
                                      (__bridge void *)pcp, (__bridge void *)pfl,
                                      (__bridge void *)pmf, (__bridge void *)pcm,
                                      NULL, NULL) == BM_ERR_ARG,
              "MF private HETERO rejects");
        CHECK_OK(bm_gpu_comb_maxflow_f32(cg, &d, (__bridge void *)prp, (__bridge void *)pci,
                                         (__bridge void *)pcp, (__bridge void *)pfl,
                                         (__bridge void *)pmf, (__bridge void *)pcm,
                                         NULL, NULL),
                 "MF private GPU");
        read_private(dev, q, pfl, fl, g.E * 4u);
        read_private(dev, q, pmf, mf, 4u);
        read_private(dev, q, pcm, cm, g.V);
        audit_maxflow_outputs(&d, g.rp, g.ci, g.cap, fl, mf, cm, 1, "MF priv GPU");
        CHECK_OK(bm_gpu_comb_maxflow_f32(ca, &d, (__bridge void *)prp, (__bridge void *)pci,
                                         (__bridge void *)pcp, (__bridge void *)pfl,
                                         (__bridge void *)pmf, (__bridge void *)pcm,
                                         NULL, NULL),
                 "MF private AUTO");
        free(fl);
        free(cm);
        free_graph(&g);
    }

    bm_gpu_comb_free(cg);
    bm_gpu_comb_free(ca);
    bm_gpu_comb_free(cc);
    bm_gpu_comb_free(ch);
}

// ---------------------------------------------------------------------------
// SAT AUTO/HETERO routing: one restart per call is CPU work, a wide restart
// set is GPU work, and the engine AUTO picks must be bit-identical to that
// engine's own output.
// ---------------------------------------------------------------------------

static void test_hw_sat_auto_route(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    const uint32_t N = 2000u, M = 8520u, nnz = M * 3u;
    uint32_t *cp = (uint32_t *)malloc((M + 1u) * sizeof(uint32_t));
    int32_t *cl = (int32_t *)malloc((size_t)nnz * sizeof(int32_t));
    uint8_t ref_a[2000], got_a[2000];
    make_planted_3sat(N, M, 90210ull, cp, cl);

    bm_gpu_comb *cc = create_ctx(dev, q, BM_COMB_CPU, "SAT route CPU");
    bm_gpu_comb *ca = create_ctx(dev, q, BM_COMB_AUTO, "SAT route AUTO");
    bm_gpu_comb *ch = create_ctx(dev, q, BM_COMB_HETERO, "SAT route HETERO");
    if (!cc || !ca || !ch) {
        free(cp);
        free(cl);
        return;
    }

    id<MTLBuffer> bcp = make_shared(dev, cp, (M + 1u) * 4u);
    id<MTLBuffer> bcl = make_shared(dev, cl, (size_t)nnz * 4u);
    id<MTLBuffer> ba = make_shared(dev, NULL, 2000u);
    id<MTLBuffer> bu = make_shared(dev, NULL, 4u);
    id<MTLBuffer> bf = make_shared(dev, NULL, 4u);

    // A single long restart: 100000 flips is 1.6e6 in the old replica x flip
    // product the cut used, but one restart never fills a 32-lane simdgroup.
    {
        bm_comb_sat_desc d = {.n_vars = N, .n_clauses = M, .nnz = nnz,
                              .replicas = 1u, .max_flips = 100000u,
                              .mode = BM_COMB_SAT_PROBSAT_POLY,
                              .param_cb = 2.3f, .param_eps = 1.0f,
                              .seed = 424242ull};
        bm_comb_info info;
        CHECK_OK(bm_gpu_comb_sat_u32(cc, &d, (__bridge void *)bcp,
                                     (__bridge void *)bcl, (__bridge void *)ba,
                                     (__bridge void *)bu, (__bridge void *)bf,
                                     NULL, NULL, NULL, &info),
                 "SAT route CPU arm");
        memcpy(ref_a, ba.contents, 2000u);
        const uint32_t ref_u = ((const uint32_t *)bu.contents)[0];
        const uint32_t ref_f = ((const uint32_t *)bf.contents)[0];
        audit_sat_outputs(N, M, 1u, cp, cl, ref_a, &ref_u, "SAT route CPU arm");

        CHECK_OK(bm_gpu_comb_sat_u32(ca, &d, (__bridge void *)bcp,
                                     (__bridge void *)bcl, (__bridge void *)ba,
                                     (__bridge void *)bu, (__bridge void *)bf,
                                     NULL, NULL, NULL, &info),
                 "SAT route AUTO arm");
        CHECK(info.gpu_items == 0u && info.cpu_items == 1u,
              "SAT AUTO put a single 100000-flip restart on the GPU "
              "(gpu_items=%llu cpu_items=%llu)",
              (unsigned long long)info.gpu_items,
              (unsigned long long)info.cpu_items);
        memcpy(got_a, ba.contents, 2000u);
        CHECK(memcmp(ref_a, got_a, 2000u) == 0 &&
                  ref_u == ((const uint32_t *)bu.contents)[0] &&
                  ref_f == ((const uint32_t *)bf.contents)[0],
              "SAT AUTO output differs from the CPU engine");

        CHECK_OK(bm_gpu_comb_sat_u32(ch, &d, (__bridge void *)bcp,
                                     (__bridge void *)bcl, (__bridge void *)ba,
                                     (__bridge void *)bu, (__bridge void *)bf,
                                     NULL, NULL, NULL, &info),
                 "SAT route HETERO arm");
        CHECK(info.gpu_items == 0u,
              "SAT HETERO put a single 100000-flip restart on the GPU "
              "(gpu_items=%llu)", (unsigned long long)info.gpu_items);
        memcpy(got_a, ba.contents, 2000u);
        CHECK(memcmp(ref_a, got_a, 2000u) == 0 &&
                  ref_u == ((const uint32_t *)bu.contents)[0] &&
                  ref_f == ((const uint32_t *)bf.contents)[0],
              "SAT HETERO output differs from the CPU engine");
    }

    // A wide restart set on the same formula: the GPU wins this one, so AUTO
    // must keep sending it there.
    {
        bm_comb_sat_desc d = {.n_vars = N, .n_clauses = M, .nnz = nnz,
                              .replicas = 1024u, .max_flips = 8192u,
                              .mode = BM_COMB_SAT_PROBSAT_POLY,
                              .param_cb = 2.3f, .param_eps = 1.0f,
                              .seed = 5150ull};
        id<MTLBuffer> wa = make_shared(dev, NULL, 1024u * N);
        id<MTLBuffer> wu = make_shared(dev, NULL, 1024u * 4u);
        id<MTLBuffer> wf = make_shared(dev, NULL, 1024u * 4u);
        bm_comb_info info;
        CHECK_OK(bm_gpu_comb_sat_u32(ca, &d, (__bridge void *)bcp,
                                     (__bridge void *)bcl, (__bridge void *)wa,
                                     (__bridge void *)wu, (__bridge void *)wf,
                                     NULL, NULL, NULL, &info),
                 "SAT route AUTO wide arm");
        CHECK(info.gpu_items == 1024u && info.cpu_items == 0u,
              "SAT AUTO kept 1024 restarts off the GPU "
              "(gpu_items=%llu cpu_items=%llu)",
              (unsigned long long)info.gpu_items,
              (unsigned long long)info.cpu_items);
    }

    free(cp);
    free(cl);
    bm_gpu_comb_free(cc);
    bm_gpu_comb_free(ca);
    bm_gpu_comb_free(ch);
}

// ---------------------------------------------------------------------------
// PT AUTO/HETERO routing: a ladder no wider than the CPU threads, or a lattice
// the CPU can hold in cache, is CPU work, and the engine AUTO picks must be
// bit-identical to that engine's own output.
// ---------------------------------------------------------------------------

static void test_hw_pt_auto_route(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    const uint32_t n = 2048u, R = 10u, sweeps = 64u;
    float *J = (float *)malloc((size_t)n * n * sizeof(float));
    fill_sym_ising(n, J, NULL, 1.0f / sqrt((double)n), 70021ull);

    bm_gpu_comb *cc = create_ctx(dev, q, BM_COMB_CPU, "PT route CPU");
    bm_gpu_comb *ca = create_ctx(dev, q, BM_COMB_AUTO, "PT route AUTO");
    bm_gpu_comb *ch = create_ctx(dev, q, BM_COMB_HETERO, "PT route HETERO");
    if (!cc || !ca || !ch) {
        free(J);
        return;
    }

    id<MTLBuffer> bJ = make_shared(dev, J, (size_t)n * n * sizeof(float));
    id<MTLBuffer> bsp = make_shared(dev, NULL, R * n);
    id<MTLBuffer> ben = make_shared(dev, NULL, R * 4u);
    int8_t ref_s[10 * 2048], got_s[10 * 2048];
    float ref_e[10];

    bm_comb_pt_desc d = {.n = n, .replicas = R, .sweeps = sweeps,
                         .swap_interval = 1u, .beta_min = 0.1f,
                         .beta_max = 5.0f, .seed = 15802ull};
    bm_comb_info info;
    CHECK_OK(bm_gpu_comb_pt_f32(cc, &d, (__bridge void *)bJ, nil, nil,
                                (__bridge void *)bsp, (__bridge void *)ben, nil,
                                nil, nil, NULL, &info),
             "PT route CPU arm");
    memcpy(ref_s, bsp.contents, (size_t)R * n);
    memcpy(ref_e, ben.contents, (size_t)R * 4u);
    audit_ising_outputs(n, R, J, NULL, ref_s, ref_e, 1e-4, "PT route CPU arm");

    CHECK_OK(bm_gpu_comb_pt_f32(ca, &d, (__bridge void *)bJ, nil, nil,
                                (__bridge void *)bsp, (__bridge void *)ben, nil,
                                nil, nil, NULL, &info),
             "PT route AUTO arm");
    CHECK(info.gpu_items == 0u && info.cpu_items == R,
          "PT AUTO put a %u-replica ladder on %u spins on the GPU "
          "(gpu_items=%llu cpu_items=%llu)",
          R, n, (unsigned long long)info.gpu_items,
          (unsigned long long)info.cpu_items);
    memcpy(got_s, bsp.contents, (size_t)R * n);
    CHECK(memcmp(ref_s, got_s, (size_t)R * n) == 0 &&
              memcmp(ref_e, ben.contents, (size_t)R * 4u) == 0,
          "PT AUTO output differs from the CPU engine");

    CHECK_OK(bm_gpu_comb_pt_f32(ch, &d, (__bridge void *)bJ, nil, nil,
                                (__bridge void *)bsp, (__bridge void *)ben, nil,
                                nil, nil, NULL, &info),
             "PT route HETERO arm");
    CHECK(info.gpu_items == 0u,
          "PT HETERO put a %u-replica ladder on %u spins on the GPU "
          "(gpu_items=%llu)", R, n, (unsigned long long)info.gpu_items);
    memcpy(got_s, bsp.contents, (size_t)R * n);
    CHECK(memcmp(ref_s, got_s, (size_t)R * n) == 0 &&
              memcmp(ref_e, ben.contents, (size_t)R * 4u) == 0,
          "PT HETERO output differs from the CPU engine");

    free(J);
    bm_gpu_comb_free(cc);
    bm_gpu_comb_free(ca);
    bm_gpu_comb_free(ch);
}

// ---------------------------------------------------------------------------
// Single-CB 6-op _encode chaining with off4=4u canaries, 12 concurrent CBs,
// pre-encoder atomicity, status priority, and 32-bit offset guard
// ---------------------------------------------------------------------------

static void test_hw_encode_and_priority(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_comb *cg = create_ctx(dev, q, BM_COMB_GPU, "enc GPU");
    if (!cg) return;

    float J[16 * 16], h[16];
    fill_sym_ising(16u, J, h, 0.4f, 601ull);
    id<MTLBuffer> bJ = make_shared(dev, J, sizeof J);
    id<MTLBuffer> bh = make_shared(dev, h, sizeof h);

    float c2[16 * 2];
    for (uint32_t i = 0u; i < 16u; i++) {
        double a = 2.0 * M_PI * (double)i / 16.0;
        c2[2u * i] = (float)cos(a);
        c2[2u * i + 1u] = (float)sin(a);
    }
    id<MTLBuffer> bgeom = make_shared(dev, c2, sizeof c2);

    float C[4 * 16 * 16];
    rng64 rng = {602ull};
    for (size_t k = 0u; k < 4u * 256u; k++) C[k] = rng_sym(&rng);
    id<MTLBuffer> bC = make_shared(dev, C, sizeof C);

    uint32_t cp[121];
    int32_t cl[360];
    make_planted_3sat(30u, 120u, 603ull, cp, cl);
    id<MTLBuffer> bcp = make_shared(dev, cp, sizeof cp);
    id<MTLBuffer> bcl = make_shared(dev, cl, sizeof cl);

    csr_graph g = make_grid_graph(6u, 6u, 1.0f, 604ull);
    id<MTLBuffer> brp = make_shared(dev, g.rp, (g.V + 1u) * 4u);
    id<MTLBuffer> bci = make_shared(dev, g.ci, g.E * 4u);
    id<MTLBuffer> bcap = make_shared(dev, g.cap, g.E * 4u);

    size_t o_sb_s, o_sb_e, o_sb_sm, o_pt_s, o_pt_e, o_pt_sm;
    size_t o_ts_t, o_ts_l, o_ts_sm, o_lp_a, o_lp_u, o_lp_v, o_lp_t, o_lp_sm;
    size_t o_sa_a, o_sa_u, o_sa_sm, o_mf_f, o_mf_m, o_mf_c, o_mf_sm;
    id<MTLBuffer> sb_s = make_guarded(dev, 8u * 16u, &o_sb_s);
    id<MTLBuffer> sb_e = make_guarded(dev, 8u * 4u, &o_sb_e);
    id<MTLBuffer> sb_sm = make_guarded(dev, 16u, &o_sb_sm);
    id<MTLBuffer> pt_s = make_guarded(dev, 8u * 16u, &o_pt_s);
    id<MTLBuffer> pt_e = make_guarded(dev, 8u * 4u, &o_pt_e);
    id<MTLBuffer> pt_sm = make_guarded(dev, 16u, &o_pt_sm);
    id<MTLBuffer> ts_t = make_guarded(dev, 4u * 16u * 4u, &o_ts_t);
    id<MTLBuffer> ts_l = make_guarded(dev, 4u * 4u, &o_ts_l);
    id<MTLBuffer> ts_sm = make_guarded(dev, 16u, &o_ts_sm);
    id<MTLBuffer> lp_a = make_guarded(dev, 4u * 16u * 4u, &o_lp_a);
    id<MTLBuffer> lp_u = make_guarded(dev, 4u * 16u * 4u, &o_lp_u);
    id<MTLBuffer> lp_v = make_guarded(dev, 4u * 16u * 4u, &o_lp_v);
    id<MTLBuffer> lp_t = make_guarded(dev, 4u * 4u, &o_lp_t);
    id<MTLBuffer> lp_sm = make_guarded(dev, 16u, &o_lp_sm);
    id<MTLBuffer> sa_a = make_guarded(dev, 8u * 30u, &o_sa_a);
    id<MTLBuffer> sa_u = make_guarded(dev, 8u * 4u, &o_sa_u);
    id<MTLBuffer> sa_sm = make_guarded(dev, 16u, &o_sa_sm);
    id<MTLBuffer> mf_f = make_guarded(dev, g.E * 4u, &o_mf_f);
    id<MTLBuffer> mf_m = make_guarded(dev, 4u, &o_mf_m);
    id<MTLBuffer> mf_c = make_guarded(dev, g.V, &o_mf_c);
    id<MTLBuffer> mf_sm = make_guarded(dev, 16u, &o_mf_sm);

    bm_comb_sb_desc dsb = {.n = 16u, .replicas = 8u, .steps = 40u, .dt = 0.7f,
                           .a0 = 1.0f, .seed = 1ull};
    bm_comb_pt_desc dpt = {.n = 16u, .replicas = 8u, .sweeps = 32u,
                           .swap_interval = 4u, .beta_min = 0.2f,
                           .beta_max = 1.2f, .seed = 2ull};
    bm_comb_tsp_desc dts = {.n = 16u, .batch = 4u, .max_iters = 200u,
                            .input_kind = BM_COMB_TSP_COORDS_2D, .seed = 3ull};
    bm_comb_lap_desc dlp = {.n = 16u, .batch = 4u};
    bm_comb_sat_desc dsa = {.n_vars = 30u, .n_clauses = 120u, .nnz = 360u,
                            .replicas = 8u, .max_flips = 5000u, .seed = 4ull};
    bm_comb_maxflow_desc dmf = {.n_verts = g.V, .n_edges = g.E, .batch = 1u,
                                .source = 0u, .sink = g.V - 1u};

    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK_OK(bm_gpu_comb_sb_f32_encode(
                 cg, (__bridge void *)cb, &dsb, (__bridge void *)bJ, 0u,
                 (__bridge void *)bh, 0u, (__bridge void *)sb_s, o_sb_s,
                 (__bridge void *)sb_e, o_sb_e, NULL, 0u, NULL, 0u,
                 (__bridge void *)sb_sm, o_sb_sm),
             "enc SB");
    // Pre-encoder atomicity, 32-bit offset wraparound, non-4-aligned offset,
    // and buffer overlap rejection on the SAME live CB!
    CHECK(bm_gpu_comb_sb_f32_encode(
              cg, (__bridge void *)cb, &dsb, (__bridge void *)bJ,
              (size_t)UINT32_MAX, (__bridge void *)bh, 0u,
              (__bridge void *)sb_s, o_sb_s, (__bridge void *)sb_e, o_sb_e,
              NULL, 0u, NULL, 0u, NULL, 0u) == BM_ERR_ARG,
          "enc 32-bit offset guard");
    CHECK(bm_gpu_comb_sb_f32_encode(
              cg, (__bridge void *)cb, &dsb, (__bridge void *)bJ, 2u,
              (__bridge void *)bh, 0u, (__bridge void *)sb_s, o_sb_s,
              (__bridge void *)sb_e, o_sb_e, NULL, 0u, NULL, 0u, NULL, 0u) ==
              BM_ERR_ARG,
          "enc non-4-aligned offset guard");
    CHECK(bm_gpu_comb_sb_f32_encode(
              cg, (__bridge void *)cb, &dsb, (__bridge void *)bJ, 0u,
              (__bridge void *)bh, 0u, (__bridge void *)bJ, 0u,
              (__bridge void *)sb_e, o_sb_e, NULL, 0u, NULL, 0u, NULL, 0u) ==
              BM_ERR_ARG,
          "enc overlap rejection");
    CHECK_OK(bm_gpu_comb_pt_f32_encode(
                 cg, (__bridge void *)cb, &dpt, (__bridge void *)bJ, 0u,
                 (__bridge void *)bh, 0u, NULL, 0u, (__bridge void *)pt_s,
                 o_pt_s, (__bridge void *)pt_e, o_pt_e, NULL, 0u, NULL, 0u,
                 NULL, 0u, (__bridge void *)pt_sm, o_pt_sm),
             "enc PT");
    CHECK_OK(bm_gpu_comb_tsp_2opt_f32_encode(
                 cg, (__bridge void *)cb, &dts, (__bridge void *)bgeom, 0u,
                 NULL, 0u, (__bridge void *)ts_t, o_ts_t,
                 (__bridge void *)ts_l, o_ts_l, NULL, 0u, NULL, 0u,
                 (__bridge void *)ts_sm, o_ts_sm),
             "enc TSP");
    CHECK_OK(bm_gpu_comb_lap_f32_encode(
                 cg, (__bridge void *)cb, &dlp, (__bridge void *)bC, 0u,
                 (__bridge void *)lp_a, o_lp_a, (__bridge void *)lp_u, o_lp_u,
                 (__bridge void *)lp_v, o_lp_v, (__bridge void *)lp_t, o_lp_t,
                 (__bridge void *)lp_sm, o_lp_sm),
             "enc LAP");
    CHECK_OK(bm_gpu_comb_sat_u32_encode(
                 cg, (__bridge void *)cb, &dsa, (__bridge void *)bcp, 0u,
                 (__bridge void *)bcl, 0u, (__bridge void *)sa_a, o_sa_a,
                 (__bridge void *)sa_u, o_sa_u, NULL, 0u, NULL, 0u, NULL, 0u,
                 (__bridge void *)sa_sm, o_sa_sm),
             "enc SAT");
    CHECK_OK(bm_gpu_comb_maxflow_f32_encode(
                 cg, (__bridge void *)cb, &dmf, (__bridge void *)brp, 0u,
                 (__bridge void *)bci, 0u, (__bridge void *)bcap, 0u,
                 (__bridge void *)mf_f, o_mf_f, (__bridge void *)mf_m, o_mf_m,
                 (__bridge void *)mf_c, o_mf_c, (__bridge void *)mf_sm,
                 o_mf_sm),
             "enc MF");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "6-op single CB status");

    check_guards(sb_s, o_sb_s, 8u * 16u, "SB sp");
    check_guards(sb_e, o_sb_e, 8u * 4u, "SB en");
    check_guards(sb_sm, o_sb_sm, 16u, "SB sm");
    check_guards(pt_s, o_pt_s, 8u * 16u, "PT sp");
    check_guards(pt_e, o_pt_e, 8u * 4u, "PT en");
    check_guards(pt_sm, o_pt_sm, 16u, "PT sm");
    check_guards(ts_t, o_ts_t, 4u * 16u * 4u, "TSP t");
    check_guards(ts_l, o_ts_l, 4u * 4u, "TSP l");
    check_guards(ts_sm, o_ts_sm, 16u, "TSP sm");
    check_guards(lp_a, o_lp_a, 4u * 16u * 4u, "LAP a");
    check_guards(lp_u, o_lp_u, 4u * 16u * 4u, "LAP u");
    check_guards(lp_v, o_lp_v, 4u * 16u * 4u, "LAP v");
    check_guards(lp_t, o_lp_t, 4u * 4u, "LAP t");
    check_guards(lp_sm, o_lp_sm, 16u, "LAP sm");
    check_guards(sa_a, o_sa_a, 8u * 30u, "SAT a");
    check_guards(sa_u, o_sa_u, 8u * 4u, "SAT u");
    check_guards(sa_sm, o_sa_sm, 16u, "SAT sm");
    check_guards(mf_f, o_mf_f, g.E * 4u, "MF f");
    check_guards(mf_m, o_mf_m, 4u, "MF m");
    check_guards(mf_c, o_mf_c, g.V, "MF c");
    check_guards(mf_sm, o_mf_sm, 16u, "MF sm");

    audit_ising_outputs(16u, 8u, J, h, (const int8_t *)sb_s.contents + o_sb_s,
                        (const float *)((const uint8_t *)sb_e.contents + o_sb_e),
                        1e-4, "1CB SB");
    audit_ising_outputs(16u, 8u, J, h, (const int8_t *)pt_s.contents + o_pt_s,
                        (const float *)((const uint8_t *)pt_e.contents + o_pt_e),
                        1e-4, "1CB PT");
    audit_tsp_outputs(&dts, c2, NULL,
                      (const uint32_t *)((const uint8_t *)ts_t.contents + o_ts_t),
                      (const float *)((const uint8_t *)ts_l.contents + o_ts_l),
                      NULL, "1CB TSP");
    audit_lap_outputs(16u, 4u, C,
                      (const uint32_t *)((const uint8_t *)lp_a.contents + o_lp_a),
                      (const float *)((const uint8_t *)lp_u.contents + o_lp_u),
                      (const float *)((const uint8_t *)lp_v.contents + o_lp_v),
                      (const float *)((const uint8_t *)lp_t.contents + o_lp_t),
                      5e-4, "1CB LAP");
    audit_sat_outputs(30u, 120u, 8u, cp, cl,
                      (const uint8_t *)sa_a.contents + o_sa_a,
                      (const uint32_t *)((const uint8_t *)sa_u.contents + o_sa_u),
                      "1CB SAT");
    audit_maxflow_outputs(&dmf, g.rp, g.ci, g.cap,
                          (const float *)((const uint8_t *)mf_f.contents + o_mf_f),
                          (const float *)((const uint8_t *)mf_m.contents + o_mf_m),
                          (const uint8_t *)mf_c.contents + o_mf_c, 1, "1CB MF");

    id<MTLBuffer> sms[6] = {sb_sm, pt_sm, ts_sm, lp_sm, sa_sm, mf_sm};
    size_t sm_offs[6] = {o_sb_sm, o_pt_sm, o_ts_sm, o_lp_sm, o_sa_sm, o_mf_sm};
    for (int i = 0; i < 6; i++) {
        const float *f32 =
            (const float *)((const uint8_t *)sms[i].contents + sm_offs[i]);
        CHECK(f32[3] == 0.0f, "1CB summary[%d] status=%.1f != 0", i,
              (double)f32[3]);
    }

    // 12 concurrent command buffers in flight on the MTLSharedEvent scratch pool
    {
        id<MTLCommandBuffer> cbs[12];
        id<MTLBuffer> out_a[12], out_t[12];
        for (int k = 0; k < 12; k++) {
            out_a[k] = make_shared(dev, NULL, 4u * 16u * 4u);
            out_t[k] = make_shared(dev, NULL, 4u * 4u);
            cbs[k] = [q commandBuffer];
            CHECK_OK(bm_gpu_comb_lap_f32_encode(
                         cg, (__bridge void *)cbs[k], &dlp,
                         (__bridge void *)bC, 0u, (__bridge void *)out_a[k], 0u,
                         NULL, 0u, NULL, 0u, (__bridge void *)out_t[k], 0u,
                         NULL, 0u),
                     "12CB encode");
            [cbs[k] commit];
        }
        for (int k = 0; k < 12; k++) {
            [cbs[k] waitUntilCompleted];
            CHECK(cbs[k].status == MTLCommandBufferStatusCompleted, "12CB[%d]", k);
            audit_lap_outputs(16u, 4u, C, (const uint32_t *)out_a[k].contents,
                              NULL, NULL, (const float *)out_t[k].contents, 5e-4,
                              "12CB LAP");
        }
    }

    // GPU NONFINITE > RANGE status priority parity (sync + _encode)
    {
        uint32_t brp_v[4] = {0u, 2u, 2u, 2u}, bci_v[2] = {99u, 2u};
        float bcap_v[2] = {-1.0f, NAN};
        id<MTLBuffer> p1 = make_shared(dev, brp_v, sizeof brp_v);
        id<MTLBuffer> p2 = make_shared(dev, bci_v, sizeof bci_v);
        id<MTLBuffer> p3 = make_shared(dev, bcap_v, sizeof bcap_v);
        id<MTLBuffer> pf = make_shared(dev, NULL, 8u);
        id<MTLBuffer> pm = make_shared(dev, NULL, 4u);
        id<MTLBuffer> psm = make_shared(dev, NULL, 16u);
        bm_comb_maxflow_desc dm2 = {.n_verts = 3u, .n_edges = 2u, .batch = 1u,
                                    .source = 0u, .sink = 2u};
        CHECK(bm_gpu_comb_maxflow_f32(cg, &dm2, (__bridge void *)p1,
                                      (__bridge void *)p2, (__bridge void *)p3,
                                      (__bridge void *)pf, (__bridge void *)pm,
                                      NULL, NULL, NULL) == BM_ERR_NONFINITE,
              "GPU MF NONFINITE > RANGE");
        bm_gpu_comb *ch2 = create_ctx(dev, q, BM_COMB_HETERO, "prio HETERO");
        if (ch2 != NULL) {
            CHECK(bm_gpu_comb_maxflow_f32(ch2, &dm2, (__bridge void *)p1,
                                          (__bridge void *)p2,
                                          (__bridge void *)p3,
                                          (__bridge void *)pf,
                                          (__bridge void *)pm, NULL, NULL,
                                          NULL) == BM_ERR_NONFINITE,
                  "HETERO MF NONFINITE > RANGE");
            bm_gpu_comb_free(ch2);
        }
        id<MTLCommandBuffer> cb2 = [q commandBuffer];
        CHECK_OK(bm_gpu_comb_maxflow_f32_encode(
                     cg, (__bridge void *)cb2, &dm2, (__bridge void *)p1, 0u,
                     (__bridge void *)p2, 0u, (__bridge void *)p3, 0u,
                     (__bridge void *)pf, 0u, (__bridge void *)pm, 0u, NULL, 0u,
                     (__bridge void *)psm, 0u),
                 "enc MF bad input");
        [cb2 commit];
        [cb2 waitUntilCompleted];
        const float st_code = ((const float *)psm.contents)[3];
        CHECK(st_code == 1.0f, "enc MF summary status=%.1f expected 1.0 (NONFINITE)",
              (double)st_code);
    }

    free_graph(&g);
    bm_gpu_comb_free(cg);
}

// ---------------------------------------------------------------------------
// Extreme HETERO splits (0.01/0.5/0.99), unaligned fallback, and TRUE 66-call
// steady info == NULL recalibration test
// ---------------------------------------------------------------------------

static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    bm_gpu_comb *ch = create_ctx(dev, q, BM_COMB_HETERO, "hetero split");
    if (!ch) return;

    const uint32_t n = 32u, B = 128u;
    float *C = (float *)malloc((size_t)B * n * n * 4u);
    rng64 rng = {15812ull};
    for (size_t k = 0u; k < (size_t)B * n * n; k++) C[k] = rng_sym(&rng) * 5.0f;
    id<MTLBuffer> bC = make_shared(dev, C, (size_t)B * n * n * 4u);
    id<MTLBuffer> ba = make_shared(dev, NULL, (size_t)B * n * 4u);
    id<MTLBuffer> bu = make_shared(dev, NULL, (size_t)B * n * 4u);
    id<MTLBuffer> bv = make_shared(dev, NULL, (size_t)B * n * 4u);
    id<MTLBuffer> bt = make_shared(dev, NULL, (size_t)B * 4u);
    bm_comb_lap_desc d = {.n = n, .batch = B};

    const float splits[3] = {0.01f, 0.5f, 0.99f};
    for (int s = 0; s < 3; s++) {
        CHECK_OK(bm_gpu_comb_set_split(ch, splits[s]), "set_split");
        bm_comb_info info;
        CHECK_OK(bm_gpu_comb_lap_f32(ch, &d, (__bridge void *)bC,
                                     (__bridge void *)ba, (__bridge void *)bu,
                                     (__bridge void *)bv, (__bridge void *)bt,
                                     NULL, &info),
                 "HETERO LAP fixed split");
        CHECK(info.gpu_items + info.cpu_items == B, "HETERO split sum");
        if (splits[s] == 0.5f) {
            CHECK(info.gpu_items > 0u && info.cpu_items > 0u &&
                      (info.gpu_items % 32u) == 0u,
                  "HETERO 0.5 split gpu=%llu cpu=%llu",
                  (unsigned long long)info.gpu_items,
                  (unsigned long long)info.cpu_items);
        }
        audit_lap_outputs(n, B, C, (const uint32_t *)ba.contents,
                          (const float *)bu.contents, (const float *)bv.contents,
                          (const float *)bt.contents, 5e-4, "HETERO LAP split");
    }

    // Small unaligned batch B=16 <= step=32 must NEVER force an unaligned split!
    {
        CHECK_OK(bm_gpu_comb_set_split(ch, 0.5f), "set_split 0.5 small");
        bm_comb_lap_desc ds = {.n = n, .batch = 16u};
        bm_comb_info info;
        CHECK_OK(bm_gpu_comb_lap_f32(ch, &ds, (__bridge void *)bC,
                                     (__bridge void *)ba, (__bridge void *)bu,
                                     (__bridge void *)bv, (__bridge void *)bt,
                                     NULL, &info),
                 "HETERO LAP small whole-job");
        CHECK(info.gpu_items == 0u || info.cpu_items == 0u,
              "HETERO small batch forced unaligned split (%llu / %llu)",
              (unsigned long long)info.gpu_items,
              (unsigned long long)info.cpu_items);
    }

    // TRUE 66-call steady info == NULL recalibration test (fresh handle, frac=0)
    bm_gpu_comb_free(ch);
    ch = create_ctx(dev, q, BM_COMB_HETERO, "hetero recal");
    if (ch != NULL) {
        for (int call = 0; call < 66; call++) {
            CHECK_OK(bm_gpu_comb_lap_f32(ch, &d, (__bridge void *)bC,
                                         (__bridge void *)ba,
                                         (__bridge void *)bu,
                                         (__bridge void *)bv,
                                         (__bridge void *)bt, NULL, NULL),
                     "HETERO 66-call recal (info==NULL)");
            if (call == 0 || call == 31 || call == 32 || call == 63 ||
                call == 65) {
                audit_lap_outputs(n, B, C, (const uint32_t *)ba.contents,
                                  (const float *)bu.contents,
                                  (const float *)bv.contents,
                                  (const float *)bt.contents, 5e-4,
                                  "66-call recal");
            }
        }
        bm_gpu_comb_free(ch);
    }
    free(C);
}

// ---------------------------------------------------------------------------
// 4-caller shared-handle GPU & HETERO TSan concurrency stress
// ---------------------------------------------------------------------------

typedef struct hw_stress_arg {
    id<MTLDevice> dev;
    bm_gpu_comb *ctx;
    uint32_t tid;
} hw_stress_arg;

static void *hw_stress_worker(void *varg)
{
    @autoreleasepool {
        hw_stress_arg *a = (hw_stress_arg *)varg;
        const uint32_t n = 24u, B = 64u;
        float *C = (float *)malloc((size_t)B * n * n * 4u);
        rng64 rng = {9000ull + a->tid};
        for (size_t k = 0u; k < (size_t)B * n * n; k++) C[k] = rng_sym(&rng);
        id<MTLBuffer> bC = make_shared(a->dev, C, (size_t)B * n * n * 4u);
        id<MTLBuffer> ba = make_shared(a->dev, NULL, (size_t)B * n * 4u);
        id<MTLBuffer> bu = make_shared(a->dev, NULL, (size_t)B * n * 4u);
        id<MTLBuffer> bv = make_shared(a->dev, NULL, (size_t)B * n * 4u);
        id<MTLBuffer> bt = make_shared(a->dev, NULL, (size_t)B * 4u);
        bm_comb_lap_desc d = {.n = n, .batch = B};
        for (int it = 0; it < 3; it++) {
            CHECK_OK(bm_gpu_comb_lap_f32(
                         a->ctx, &d, (__bridge void *)bC, (__bridge void *)ba,
                         (__bridge void *)bu, (__bridge void *)bv,
                         (__bridge void *)bt, NULL, NULL),
                     "HW shared stress LAP");
        }
        audit_lap_outputs(n, B, C, (const uint32_t *)ba.contents,
                          (const float *)bu.contents, (const float *)bv.contents,
                          (const float *)bt.contents, 5e-4, "HW stress");
        free(C);
    }
    return NULL;
}

static void test_hw_concurrency(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    const bm_comb_mode modes[2] = {BM_COMB_GPU, BM_COMB_HETERO};
    for (int m = 0; m < 2; m++) {
        bm_gpu_comb *ctx = create_ctx(dev, q, modes[m], "hw stress");
        if (!ctx) continue;
        pthread_t th[4];
        hw_stress_arg args[4];
        for (uint32_t i = 0u; i < 4u; i++) {
            args[i] = (hw_stress_arg){dev, ctx, i};
            CHECK(pthread_create(&th[i], NULL, hw_stress_worker, &args[i]) == 0,
                  "pthread_create hw stress");
        }
        for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
        bm_gpu_comb_free(ctx);
    }
}

// ---------------------------------------------------------------------------
// Audit hardening regression tests (CPU & HW)
// ---------------------------------------------------------------------------

static void test_cpu_hardening(void)
{
    // 1. SB dt * a0 overflow -> BM_ERR_NONFINITE (never silent NaN -> -1 spin).
    {
        float J[16] = {0}, h[4] = {0}, en[4];
        int8_t sp[16];
        fill_sym_ising(4u, J, h, 1.0f, 15850ull);
        bm_comb_sb_desc d = {.n = 4u, .replicas = 4u, .steps = 4u,
                             .variant = BM_COMB_SB_BALLISTIC, .dt = 1e30f,
                             .a0 = 1e30f, .seed = 1ull};
        CHECK(bm_cpu_comb_sb_f32(&d, J, h, sp, en, NULL, NULL, NULL, NULL) ==
                  BM_ERR_NONFINITE,
              "CPU SB dt*a0 overflow must return NONFINITE");
    }

    // 2. SB large diagonal + tiny off-diagonal (N >= 128 NEON scan path) must
    //    NOT suffer diagonal subtraction cancellation in c0 auto-scaling.
    {
        const uint32_t n = 128u, R = 8u;
        float *J = (float *)malloc((size_t)n * n * sizeof(float));
        float *h = (float *)malloc(n * sizeof(float));
        int8_t *sp = (int8_t *)malloc((size_t)R * n);
        float *en = (float *)malloc(R * sizeof(float));
        fill_sym_ising(n, J, h, 1e-3f, 15851ull);
        for (uint32_t i = 0u; i < n; i++) J[(size_t)i * n + i] = 1e7f;
        bm_comb_sb_desc d = {.n = n, .replicas = R, .steps = 10u,
                             .variant = BM_COMB_SB_BALLISTIC, .dt = 0.5f,
                             .a0 = 1.0f, .c0 = 0.0f, .seed = 5ull};
        CHECK_OK(bm_cpu_comb_sb_f32(&d, J, h, sp, en, NULL, NULL, NULL, NULL),
                 "CPU SB large-diag auto-c0");
        audit_ising_outputs(n, R, J, h, sp, en, 1e-4, "CPU SB large-diag");
        free(J);
        free(h);
        free(sp);
        free(en);
    }

    // 3. SAT clause with klen = 20 (> 16) literals verifies two-pass ProbSAT.
    {
        const uint32_t N = 24u, M = 3u, nnz = 20u + 2u + 2u;
        uint32_t cp[4] = {0u, 20u, 22u, 24u};
        int32_t cl[24];
        for (uint32_t k = 0u; k < 20u; k++) cl[k] = (int32_t)(k + 1u);
        cl[20] = 21; cl[21] = 22;
        cl[22] = -23; cl[23] = 24;
        uint8_t asg[16 * 24];
        uint32_t un[16];
        bm_comb_sat_desc d = {.n_vars = N, .n_clauses = M, .nnz = nnz,
                              .replicas = 16u, .max_flips = 200u,
                              .mode = BM_COMB_SAT_PROBSAT_POLY, .seed = 77ull};
        CHECK_OK(bm_cpu_comb_sat_u32(&d, cp, cl, asg, un, NULL, NULL, NULL,
                                     NULL, NULL),
                 "CPU SAT klen=20");
        audit_sat_outputs(N, M, 16u, cp, cl, asg, un, "CPU SAT klen=20");
    }
}

static void test_hw_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_comb *cg = create_ctx(dev, q, BM_COMB_GPU, "hardening GPU");
    if (!cg) return;

    // 1. Stale NaN in output buffer MUST NOT upgrade BM_ERR_RANGE -> NONFINITE
    //    in comb_summary on _encode (tests PT bad init_spins + MF negative cap).
    {
        float J[16 * 16];
        fill_sym_ising(16u, J, NULL, 0.25f, 15860ull);
        int8_t bad_init[8 * 16];
        memset(bad_init, 3, sizeof bad_init);
        id<MTLBuffer> bJ = make_shared(dev, J, sizeof J);
        id<MTLBuffer> binit = make_shared(dev, bad_init, sizeof bad_init);
        id<MTLBuffer> bsp = make_shared(dev, NULL, 8u * 16u);
        id<MTLBuffer> ben = make_shared(dev, NULL, 8u * 4u);
        id<MTLBuffer> bsm = make_shared(dev, NULL, 16u);
        float *enf = (float *)ben.contents;
        for (uint32_t i = 0u; i < 8u; i++) enf[i] = NAN; // stale NaN!
        bm_comb_pt_desc d = {.n = 16u, .replicas = 8u, .sweeps = 4u,
                             .swap_interval = 2u, .beta_min = 0.2f,
                             .beta_max = 1.0f, .seed = 1ull};
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK_OK(bm_gpu_comb_pt_f32_encode(
                     cg, (__bridge void *)cb, &d, (__bridge void *)bJ, 0u, NULL,
                     0u, (__bridge void *)binit, 0u, (__bridge void *)bsp, 0u,
                     (__bridge void *)ben, 0u, NULL, 0u, NULL, 0u, NULL, 0u,
                     (__bridge void *)bsm, 0u),
                 "enc PT RANGE with stale NaN");
        [cb commit];
        [cb waitUntilCompleted];
        const float code = ((const float *)bsm.contents)[3];
        CHECK(code == 2.0f,
              "comb_summary stale NaN clobbered RANGE (2.0): got %.1f",
              (double)code);
    }

    // 2. GPU SB dt * a0 overflow -> BM_ERR_NONFINITE.
    {
        float J[16 * 16];
        fill_sym_ising(16u, J, NULL, 0.5f, 15861ull);
        id<MTLBuffer> bJ = make_shared(dev, J, sizeof J);
        id<MTLBuffer> bsp = make_shared(dev, NULL, 16u * 16u);
        id<MTLBuffer> ben = make_shared(dev, NULL, 16u * 4u);
        bm_comb_sb_desc d = {.n = 16u, .replicas = 16u, .steps = 4u,
                             .variant = BM_COMB_SB_BALLISTIC, .dt = 1e30f,
                             .a0 = 1e30f, .seed = 1ull};
        CHECK(bm_gpu_comb_sb_f32(cg, &d, (__bridge void *)bJ, NULL,
                                 (__bridge void *)bsp, (__bridge void *)ben,
                                 NULL, NULL, NULL, NULL) == BM_ERR_NONFINITE,
              "GPU SB dt*a0 overflow must return NONFINITE");
    }

    // 3. GPU SAT klen = 24 (> 16) across both TG-SRAM and global fallback.
    {
        const uint32_t N = 28u, M = 2u, nnz = 24u + 2u, R = 16u;
        uint32_t cp[3] = {0u, 24u, 26u};
        int32_t cl[26];
        for (uint32_t k = 0u; k < 24u; k++) cl[k] = (int32_t)(k + 1u);
        cl[24] = -25; cl[25] = 26;
        id<MTLBuffer> bcp = make_shared(dev, cp, sizeof cp);
        id<MTLBuffer> bcl = make_shared(dev, cl, sizeof cl);
        id<MTLBuffer> ba = make_shared(dev, NULL, (size_t)R * N);
        id<MTLBuffer> bun = make_shared(dev, NULL, (size_t)R * 4u);
        bm_comb_sat_desc d = {.n_vars = N, .n_clauses = M, .nnz = nnz,
                              .replicas = R, .max_flips = 200u,
                              .mode = BM_COMB_SAT_PROBSAT_POLY, .seed = 88ull};
        CHECK_OK(bm_gpu_comb_sat_u32(cg, &d, (__bridge void *)bcp,
                                     (__bridge void *)bcl, (__bridge void *)ba,
                                     (__bridge void *)bun, NULL, NULL, NULL,
                                     NULL, NULL),
                 "GPU SAT klen=24");
        audit_sat_outputs(N, M, R, cp, cl, (const uint8_t *)ba.contents,
                          (const uint32_t *)bun.contents, "GPU SAT klen=24");
    }

    // 4. GPU LAP N=256 (lap_tg512) & N=520 (lap_global) repeated stress
    //    verifying barrier-safe dual update vs augment.
    {
        const uint32_t ns[2] = {256u, 520u};
        rng64 rng = {15862ull};
        for (int ti = 0; ti < 2; ti++) {
            const uint32_t n = ns[ti], B = (ti == 0) ? 8u : 2u;
            float *C = (float *)malloc((size_t)B * n * n * 4u);
            for (size_t k = 0u; k < (size_t)B * n * n; k++) {
                C[k] = rng_sym(&rng) * 20.0f;
            }
            id<MTLBuffer> bC = make_shared(dev, C, (size_t)B * n * n * 4u);
            id<MTLBuffer> ba = make_shared(dev, NULL, (size_t)B * n * 4u);
            id<MTLBuffer> bu = make_shared(dev, NULL, (size_t)B * n * 4u);
            id<MTLBuffer> bv = make_shared(dev, NULL, (size_t)B * n * 4u);
            id<MTLBuffer> bt = make_shared(dev, NULL, (size_t)B * 4u);
            bm_comb_lap_desc d = {.n = n, .batch = B};
            for (int rep = 0; rep < 3; rep++) {
                CHECK_OK(bm_gpu_comb_lap_f32(
                             cg, &d, (__bridge void *)bC, (__bridge void *)ba,
                             (__bridge void *)bu, (__bridge void *)bv,
                             (__bridge void *)bt, NULL, NULL),
                         "GPU LAP barrier stress");
                audit_lap_outputs(n, B, C, (const uint32_t *)ba.contents,
                                  (const float *)bu.contents,
                                  (const float *)bv.contents,
                                  (const float *)bt.contents, 5e-4,
                                  "GPU LAP barrier");
            }
            free(C);
        }
    }

    // 5. GPU TSP global fallback (N=1040 > 1024) with FIRST_IMP + OR_OPT1.
    {
        const uint32_t n = 1040u, B = 1u;
        float *c2 = (float *)malloc((size_t)n * 2u * 4u);
        rng64 rng = {15863ull};
        for (uint32_t i = 0u; i < n * 2u; i++) c2[i] = (float)rng_u01(&rng);
        id<MTLBuffer> bg = make_shared(dev, c2, (size_t)n * 2u * 4u);
        id<MTLBuffer> bt = make_shared(dev, NULL, (size_t)n * 4u);
        id<MTLBuffer> bl = make_shared(dev, NULL, 4u);
        bm_comb_tsp_desc d = {.n = n, .batch = B, .max_iters = 5u,
                              .input_kind = BM_COMB_TSP_COORDS_2D, .seed = 9ull,
                              .flags = BM_COMB_TSP_FLAG_FIRST_IMP |
                                       BM_COMB_TSP_FLAG_OR_OPT1};
        CHECK_OK(bm_gpu_comb_tsp_2opt_f32(cg, &d, (__bridge void *)bg, NULL,
                                          (__bridge void *)bt,
                                          (__bridge void *)bl, NULL, NULL, NULL,
                                          NULL),
                 "GPU TSP global FIRST_IMP|OR_OPT1");
        audit_tsp_outputs(&d, c2, NULL, (const uint32_t *)bt.contents,
                          (const float *)bl.contents, NULL, "GPU TSP glob fl");
        free(c2);
    }

    // 6. GPU MaxFlow _encode with tiny max_waves cap MUST still finalize
    //    (write finite flow_out, max_flow_out, cut_out, and summary_buf).
    {
        csr_graph g = make_grid_graph(12u, 12u, 1.0f, 15864ull);
        id<MTLBuffer> brp = make_shared(dev, g.rp, (g.V + 1u) * 4u);
        id<MTLBuffer> bci = make_shared(dev, g.ci, g.E * 4u);
        id<MTLBuffer> bcp = make_shared(dev, g.cap, g.E * 4u);
        id<MTLBuffer> bfl = make_shared(dev, NULL, g.E * 4u);
        id<MTLBuffer> bmf = make_shared(dev, NULL, 4u);
        id<MTLBuffer> bcm = make_shared(dev, NULL, g.V);
        id<MTLBuffer> bsm = make_shared(dev, NULL, 16u);
        *(float *)bmf.contents = -999.0f;
        memset(bcm.contents, 0xCC, g.V);
        bm_comb_maxflow_desc d = {.n_verts = g.V, .n_edges = g.E, .batch = 1u,
                                  .source = 0u, .sink = g.V - 1u,
                                  .max_waves = 16u};
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK_OK(bm_gpu_comb_maxflow_f32_encode(
                     cg, (__bridge void *)cb, &d, (__bridge void *)brp, 0u,
                     (__bridge void *)bci, 0u, (__bridge void *)bcp, 0u,
                     (__bridge void *)bfl, 0u, (__bridge void *)bmf, 0u,
                     (__bridge void *)bcm, 0u, (__bridge void *)bsm, 0u),
                 "enc MF small max_waves");
        [cb commit];
        [cb waitUntilCompleted];
        const float got_mf = *(const float *)bmf.contents;
        const uint8_t *got_cm = (const uint8_t *)bcm.contents;
        CHECK(isfinite(got_mf) && got_mf >= 0.0f,
              "enc MF small max_waves did not finalize (mf=%.2f)",
              (double)got_mf);
        CHECK(got_cm[0] == 1u && got_cm[g.V - 1u] <= 1u,
              "enc MF small max_waves did not write cut");
        CHECK(((const float *)bsm.contents)[3] == 0.0f,
              "enc MF small max_waves summary status != 0");
        free_graph(&g);
    }

    // 7. MaxFlow 4 GiB / tot_v scratch cap returns BM_ERR_MEMORY cleanly
    //    before opening any compute encoder.
    {
        uint32_t V = 100000u, B = 65536u;
        id<MTLBuffer> brp = make_shared(dev, NULL, ((size_t)V + 1u) * 4u);
        id<MTLBuffer> bmf = make_shared(dev, NULL, (size_t)B * 4u);
        bm_comb_maxflow_desc d = {.n_verts = V, .n_edges = 0u, .batch = B,
                                  .source = 0u, .sink = V - 1u};
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_comb_maxflow_f32_encode(
                  cg, (__bridge void *)cb, &d, (__bridge void *)brp, 0u, NULL,
                  0u, NULL, 0u, NULL, 0u, (__bridge void *)bmf, 0u, NULL, 0u,
                  NULL, 0u) == BM_ERR_MEMORY,
              "enc MF >4GiB / tot_v overflow must return BM_ERR_MEMORY");
        CHECK(bm_gpu_comb_maxflow_f32(cg, &d, (__bridge void *)brp, NULL, NULL,
                                      NULL, (__bridge void *)bmf, NULL, NULL,
                                      NULL) == BM_ERR_MEMORY,
              "sync MF >4GiB / tot_v overflow must return BM_ERR_MEMORY");
    }

    bm_gpu_comb_free(cg);
}

int main(int argc, char **argv)
{
    const int hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!hw) {
        test_cpu_validation_and_priority();
        test_cpu_sb();
        test_cpu_pt();
        test_cpu_tsp();
        test_cpu_lap();
        test_cpu_sat();
        test_cpu_maxflow();
        test_cpu_maxflow_random();
        test_cpu_concurrency();
        test_cpu_hardening();
    } else {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "No Metal device; skipping comb_hw\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            if (q == nil) {
                fprintf(stderr, "No Metal queue; skipping comb_hw\n");
                return 77;
            }
            test_hw_all_ops(dev, q);
            test_hw_lap_tie_shapes(dev, q);
            test_hw_lap_auto_route(dev, q);
            test_hw_extreme_scales(dev, q);
            test_hw_private_matrix(dev, q);
            test_hw_sat_auto_route(dev, q);
            test_hw_pt_auto_route(dev, q);
            test_hw_encode_and_priority(dev, q);
            test_hw_hetero_splits_and_recal(dev, q);
            test_hw_concurrency(dev, q);
            test_hw_hardening(dev, q);
        }
    }
    if (g_failures != 0) {
        fprintf(stderr, "test_comb%s: %d failure(s)\n", hw ? " hw" : "",
                (int)g_failures);
        return 1;
    }
    printf("test_comb%s: PASS\n", hw ? " hw" : "");
    return 0;
}
