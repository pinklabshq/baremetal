// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/qsim.h>

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,     \
                    ##__VA_ARGS__);                                            \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

#define PI_D 3.14159265358979323846264338327950288

static inline uint64_t sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double rng_u01(uint64_t *s)
{
    return (double)(sm64(s) >> 11) * 0x1.0p-53;
}

static inline double rng_sym(uint64_t *s)
{
    return 2.0 * rng_u01(s) - 1.0;
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Statevector, Pauli, & Adjoint Reference
// ---------------------------------------------------------------------------

typedef struct cd {
    double re;
    double im;
} cd;

static inline cd cd_mul(cd a, cd b)
{
    cd r = {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
    return r;
}

static inline cd cd_add(cd a, cd b)
{
    cd r = {a.re + b.re, a.im + b.im};
    return r;
}

static void ref_apply_1q(cd *psi, uint32_t n_qubits, uint32_t q, const cd u[4])
{
    const uint64_t n = 1ull << n_qubits;
    const uint64_t st = 1ull << q;
    for (uint64_t i = 0ull; i < n; i++) {
        if ((i & st) != 0ull) continue;
        const uint64_t j = i | st;
        const cd a0 = psi[i], a1 = psi[j];
        psi[i] = cd_add(cd_mul(u[0], a0), cd_mul(u[1], a1));
        psi[j] = cd_add(cd_mul(u[2], a0), cd_mul(u[3], a1));
    }
}

static void ref_apply_2q(cd *psi, uint32_t n_qubits, uint32_t q0, uint32_t q1,
                         const cd u[16])
{
    const uint64_t n = 1ull << n_qubits;
    const uint64_t s0 = 1ull << q0;
    const uint64_t s1 = 1ull << q1;
    for (uint64_t i = 0ull; i < n; i++) {
        if ((i & (s0 | s1)) != 0ull) continue;
        const uint64_t ix[4] = {i, i | s1, i | s0, i | s0 | s1};
        const cd a[4] = {psi[ix[0]], psi[ix[1]], psi[ix[2]], psi[ix[3]]};
        for (uint32_t r = 0u; r < 4u; r++) {
            cd s = {0.0, 0.0};
            for (uint32_t c = 0u; c < 4u; c++) {
                s = cd_add(s, cd_mul(u[r * 4u + c], a[c]));
            }
            psi[ix[r]] = s;
        }
    }
}

static void ref_apply_gate(cd *psi, uint32_t n_qubits, const bm_qsim_gate *g)
{
    if (g->kind >= BM_QSIM_GATE_U2 && g->kind <= BM_QSIM_GATE_U3) {
        bm_qsim_c32 uf[4];
        bm_qsim_gate_to_matrix_1q(g, uf);
        cd u[4];
        for (uint32_t i = 0u; i < 4u; i++) {
            u[i].re = (double)uf[i].re;
            u[i].im = (double)uf[i].im;
        }
        ref_apply_1q(psi, n_qubits, g->q0, u);
    } else if (g->kind >= BM_QSIM_GATE_U4 && g->kind <= BM_QSIM_GATE_RZZ) {
        bm_qsim_c32 uf[16];
        bm_qsim_gate_to_matrix_2q(g, uf);
        cd u[16];
        for (uint32_t i = 0u; i < 16u; i++) {
            u[i].re = (double)uf[i].re;
            u[i].im = (double)uf[i].im;
        }
        ref_apply_2q(psi, n_qubits, g->q0, g->q1, u);
    } else if (g->kind == BM_QSIM_GATE_TOFFOLI) {
        const uint64_t n = 1ull << n_qubits;
        const uint64_t cm = (1ull << g->q0) | (1ull << g->q1);
        const uint64_t tm = 1ull << g->q2;
        for (uint64_t i = 0ull; i < n; i++) {
            if ((i & cm) == cm && (i & tm) == 0ull) {
                cd t = psi[i];
                psi[i] = psi[i | tm];
                psi[i | tm] = t;
            }
        }
    } else if (g->kind == BM_QSIM_GATE_MCPHASE) {
        const uint64_t n = 1ull << n_qubits;
        const cd ph = {cos((double)g->theta), sin((double)g->theta)};
        for (uint64_t i = 0ull; i < n; i++) {
            if ((((uint32_t)i) & g->ctrl_mask) == g->ctrl_mask) {
                psi[i] = cd_mul(psi[i], ph);
            }
        }
    }
}

static void ref_run_circuit(cd *psi, uint32_t n_qubits,
                            const bm_qsim_gate *gates, uint32_t n_gates)
{
    for (uint32_t i = 0u; i < n_gates; i++) {
        ref_apply_gate(psi, n_qubits, &gates[i]);
    }
}

static double ref_pauli_expect(const cd *psi, uint32_t n_qubits,
                               const bm_qsim_pauli_term *terms,
                               uint32_t n_terms, double *term_out)
{
    const uint64_t n = 1ull << n_qubits;
    double tot = 0.0;
    for (uint32_t m = 0u; m < n_terms; m++) {
        const uint32_t xm = terms[m].x_mask;
        const uint32_t zm = terms[m].z_mask;
        const uint32_t ny4 = (uint32_t)__builtin_popcount(xm & zm) & 3u;
        double s = 0.0;
        for (uint64_t i = 0ull; i < n; i++) {
            const uint32_t u = (uint32_t)i;
            const cd a = psi[u];
            const cd b = psi[u ^ xm];
            const double sgn = (__builtin_popcount(u & zm) & 1) ? -1.0 : 1.0;
            double v = 0.0;
            if (ny4 == 0u) v = b.re * a.re + b.im * a.im;
            else if (ny4 == 2u) v = -(b.re * a.re + b.im * a.im);
            else if (ny4 == 1u) v = b.im * a.re - b.re * a.im;
            else v = b.re * a.im - b.im * a.re;
            s += sgn * v;
        }
        if (term_out) term_out[m] = s;
        tot += (double)terms[m].coeff * s;
    }
    return tot;
}

static void rel_l2_c32_vs_cd(const bm_qsim_c32 *got, const cd *ref, size_t n,
                             double *rel_out, double *max_out)
{
    double e2 = 0.0, r2 = 0.0, ma = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double dr = (double)got[i].re - ref[i].re;
        const double di = (double)got[i].im - ref[i].im;
        const double de = sqrt(dr * dr + di * di);
        e2 += dr * dr + di * di;
        r2 += ref[i].re * ref[i].re + ref[i].im * ref[i].im;
        if (de > ma) ma = de;
    }
    *rel_out = sqrt(e2) / (sqrt(r2) + 1e-12);
    *max_out = ma;
}

static void rel_l2_f32_vs_d(const float *got, const double *ref, size_t n,
                            double *rel_out, double *max_out)
{
    double e2 = 0.0, r2 = 0.0, ma = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double d = fabs((double)got[i] - ref[i]);
        e2 += d * d;
        r2 += ref[i] * ref[i];
        if (d > ma) ma = d;
    }
    *rel_out = sqrt(e2) / (sqrt(r2) + 1e-12);
    *max_out = ma;
}

static void make_random_state(uint32_t n_qubits, uint64_t *seed,
                              bm_qsim_c32 *out_f, cd *out_d)
{
    const uint64_t n = 1ull << n_qubits;
    double n2 = 0.0;
    for (uint64_t i = 0ull; i < n; i++) {
        const double re = rng_sym(seed);
        const double im = rng_sym(seed);
        out_d[i].re = re;
        out_d[i].im = im;
        n2 += re * re + im * im;
    }
    const double inv = 1.0 / sqrt(n2);
    for (uint64_t i = 0ull; i < n; i++) {
        out_d[i].re *= inv;
        out_d[i].im *= inv;
        out_f[i].re = (float)out_d[i].re;
        out_f[i].im = (float)out_d[i].im;
        out_d[i].re = (double)out_f[i].re;
        out_d[i].im = (double)out_f[i].im;
    }
}

static bm_qsim_gate make_gate_1q(bm_qsim_gate_kind kind, uint32_t q0,
                                 float theta, int32_t pidx)
{
    bm_qsim_gate g;
    memset(&g, 0, sizeof g);
    g.kind = kind;
    g.q0 = q0;
    g.param_idx = pidx;
    g.theta = theta;
    return g;
}

static bm_qsim_gate make_gate_2q(bm_qsim_gate_kind kind, uint32_t q0,
                                 uint32_t q1, float theta, int32_t pidx)
{
    bm_qsim_gate g;
    memset(&g, 0, sizeof g);
    g.kind = kind;
    g.q0 = q0;
    g.q1 = q1;
    g.param_idx = pidx;
    g.theta = theta;
    return g;
}

static uint32_t build_qft_circuit(uint32_t n_qubits, bm_qsim_gate *gates)
{
    uint32_t cnt = 0u;
    // Standard textbook QFT with bit-reversal SWAPs:
    // maps |x> -> (1/sqrt(N)) sum_k exp(+2 pi i x k / N) |k>.
    for (int j = (int)n_qubits - 1; j >= 0; j--) {
        gates[cnt++] = make_gate_1q(BM_QSIM_GATE_H, (uint32_t)j, 0.0f, -1);
        for (int k = j - 1; k >= 0; k--) {
            const float ang = (float)(PI_D / (double)(1ull << (j - k)));
            gates[cnt++] = make_gate_2q(BM_QSIM_GATE_CPHASE, (uint32_t)k,
                                        (uint32_t)j, ang, -1);
        }
    }
    for (uint32_t j = 0u; j < n_qubits / 2u; j++) {
        gates[cnt++] = make_gate_2q(BM_QSIM_GATE_SWAP, j,
                                    n_qubits - 1u - j, 0.0f, -1);
    }
    return cnt;
}

static uint32_t build_brickwork_circuit(uint32_t n_qubits, uint32_t depth,
                                        uint64_t *seed, bm_qsim_gate *gates,
                                        int with_params, uint32_t *n_params_out)
{
    uint32_t cnt = 0u;
    uint32_t pidx = 0u;
    for (uint32_t d = 0u; d < depth; d++) {
        for (uint32_t q = 0u; q < n_qubits; q++) {
            const float t1 = (float)(rng_sym(seed) * 2.0);
            const float t2 = (float)(rng_sym(seed) * 2.0);
            gates[cnt++] = make_gate_1q(BM_QSIM_GATE_RY, q, t1,
                                        with_params ? (int32_t)(pidx++) : -1);
            gates[cnt++] = make_gate_1q(BM_QSIM_GATE_RZ, q, t2,
                                        with_params ? (int32_t)(pidx++) : -1);
        }
        const uint32_t start = d & 1u;
        for (uint32_t q = start; q + 1u < n_qubits; q += 2u) {
            if ((d % 3u) == 0u) {
                gates[cnt++] =
                    make_gate_2q(BM_QSIM_GATE_CNOT, q, q + 1u, 0.0f, -1);
            } else if ((d % 3u) == 1u) {
                const float t = (float)(rng_sym(seed) * 1.5);
                gates[cnt++] = make_gate_2q(
                    BM_QSIM_GATE_RZZ, q, q + 1u, t,
                    with_params ? (int32_t)(pidx++) : -1);
            } else {
                const float t = (float)(rng_sym(seed) * 1.5);
                gates[cnt++] = make_gate_2q(
                    BM_QSIM_GATE_CRZ, q, q + 1u, t,
                    with_params ? (int32_t)(pidx++) : -1);
            }
        }
    }
    if (n_params_out) *n_params_out = pidx;
    return cnt;
}

static void make_haar_u4(uint64_t *seed, bm_qsim_c32 u[16])
{
    // Gram-Schmidt orthonormalization of a 4x4 random complex matrix in double.
    cd m[4][4];
    for (uint32_t r = 0u; r < 4u; r++) {
        for (uint32_t c = 0u; c < 4u; c++) {
            m[r][c].re = rng_sym(seed);
            m[r][c].im = rng_sym(seed);
        }
    }
    for (uint32_t r = 0u; r < 4u; r++) {
        for (uint32_t p = 0u; p < r; p++) {
            cd dot = {0.0, 0.0};
            for (uint32_t c = 0u; c < 4u; c++) {
                dot.re += m[p][c].re * m[r][c].re + m[p][c].im * m[r][c].im;
                dot.im += m[p][c].re * m[r][c].im - m[p][c].im * m[r][c].re;
            }
            for (uint32_t c = 0u; c < 4u; c++) {
                const cd prod = cd_mul(dot, m[p][c]);
                m[r][c].re -= prod.re;
                m[r][c].im -= prod.im;
            }
        }
        double n2 = 0.0;
        for (uint32_t c = 0u; c < 4u; c++) {
            n2 += m[r][c].re * m[r][c].re + m[r][c].im * m[r][c].im;
        }
        const double inv = 1.0 / sqrt(n2);
        for (uint32_t c = 0u; c < 4u; c++) {
            m[r][c].re *= inv;
            m[r][c].im *= inv;
            u[r * 4u + c].re = (float)m[r][c].re;
            u[r * 4u + c].im = (float)m[r][c].im;
        }
    }
}

// ---------------------------------------------------------------------------
// CPU Validation & Negative Tests (Non-HW)
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    bm_qsim_c32 psi[16];
    memset(psi, 0, sizeof psi);
    psi[0].re = 1.0f;
    bm_qsim_c32 u1[4] = {{1, 0}, {0, 0}, {0, 0}, {1, 0}};
    bm_qsim_c32 u2[16];
    memset(u2, 0, sizeof u2);
    u2[0].re = u2[5].re = u2[10].re = u2[15].re = 1.0f;

    // 1q / 2q bounds, NULL, extreme magnitude, NaN, partial overlap.
    CHECK(bm_cpu_qsim_apply_1q_f32(NULL, psi, 2u, 0u, u1, 0u) == BM_ERR_ARG,
          "1q null");
    CHECK(bm_cpu_qsim_apply_1q_f32(psi, psi, 0u, 0u, u1, 0u) == BM_ERR_ARG,
          "1q nq=0");
    CHECK(bm_cpu_qsim_apply_1q_f32(psi, psi, 31u, 0u, u1, 0u) == BM_ERR_ARG,
          "1q nq=31");
    CHECK(bm_cpu_qsim_apply_1q_f32(psi, psi, 2u, 2u, u1, 0u) == BM_ERR_ARG,
          "1q bad q");
    CHECK(bm_cpu_qsim_apply_1q_f32(psi, psi + 1, 2u, 0u, u1, 0u) == BM_ERR_ARG,
          "1q partial overlap");
    bm_qsim_c32 u1_nan[4] = {{NAN, 0}, {0, 0}, {0, 0}, {1, 0}};
    bm_qsim_c32 u1_big[4] = {{1e25f, 0}, {0, 0}, {0, 0}, {1, 0}};
    CHECK(bm_cpu_qsim_apply_1q_f32(psi, psi, 2u, 0u, u1_nan, 0u) ==
              BM_ERR_NONFINITE,
          "1q nan");
    CHECK(bm_cpu_qsim_apply_1q_f32(psi, psi, 2u, 0u, u1_big, 0u) ==
              BM_ERR_RANGE,
          "1q range");

    CHECK(bm_cpu_qsim_apply_2q_f32(psi, psi, 1u, 0u, 0u, u2, 0u) == BM_ERR_ARG,
          "2q nq=1");
    CHECK(bm_cpu_qsim_apply_2q_f32(psi, psi, 3u, 1u, 1u, u2, 0u) == BM_ERR_ARG,
          "2q q0==q1");
    CHECK(bm_cpu_qsim_apply_2q_f32(psi, psi + 1, 3u, 0u, 1u, u2, 0u) ==
              BM_ERR_ARG,
          "2q partial overlap");

    // Gate validation: Toffoli dup qubits, extreme angle, bad param_idx.
    bm_qsim_gate gt = make_gate_1q(BM_QSIM_GATE_RX, 0u, 1e8f, 0);
    CHECK(bm_qsim_gate_check(&gt, 4u, 1, 4u) == BM_ERR_RANGE, "extreme angle");
    gt.theta = NAN;
    CHECK(bm_qsim_gate_check(&gt, 4u, 1, 4u) == BM_ERR_NONFINITE, "nan angle");
    bm_qsim_gate gh = make_gate_1q(BM_QSIM_GATE_H, 0u, 0.0f, 0);
    CHECK(bm_qsim_gate_check(&gh, 4u, 1, 4u) == BM_ERR_ARG,
          "non-diff gate param_idx");
    bm_qsim_gate gtof;
    memset(&gtof, 0, sizeof gtof);
    gtof.kind = BM_QSIM_GATE_TOFFOLI;
    gtof.q0 = 0u;
    gtof.q1 = 1u;
    gtof.q2 = 1u;
    CHECK(bm_qsim_gate_check(&gtof, 4u, 0, 0u) == BM_ERR_ARG, "toffoli dup");
    gtof.q2 = 2u;
    CHECK(bm_qsim_gate_check(&gtof, 2u, 0, 0u) == BM_ERR_ARG, "toffoli nq=2");

    // Diag desc validation.
    bm_qsim_diag_desc dd;
    memset(&dd, 0, sizeof dd);
    dd.kind = BM_QSIM_DIAG_TABLE;
    dd.n_qubits = 3u;
    dd.ctrl_mask = 1u;
    dd.n_targets = 1u;
    dd.targets[0] = 0u; // overlaps ctrl_mask bit 0!
    CHECK(bm_qsim_diag_desc_check(&dd) == BM_ERR_ARG, "diag ctrl-tgt overlap");
    dd.ctrl_mask = 0u;
    dd.n_targets = 2u;
    dd.targets[0] = 1u;
    dd.targets[1] = 1u;
    CHECK(bm_qsim_diag_desc_check(&dd) == BM_ERR_ARG, "diag dup targets");

    // Pauli validation & aliasing.
    bm_qsim_pauli_term pt = {1u << 4, 0u, 1.0f, 0u};
    bm_qsim_pauli_params pp = {3u, 1u, 0u, 0u};
    float ev = 0.0f;
    CHECK(bm_cpu_qsim_pauli_expect_f32(psi, &pt, &pp, &ev, NULL, NULL) ==
              BM_ERR_ARG,
          "pauli mask out of range");
    pt.x_mask = 1u;
    pt.coeff = 1e25f;
    CHECK(bm_cpu_qsim_pauli_expect_f32(psi, &pt, &pp, &ev, NULL, NULL) ==
              BM_ERR_RANGE,
          "pauli extreme coeff");
    pt.coeff = 1.0f;
    CHECK(bm_cpu_qsim_pauli_expect_f32(psi, &pt, &pp, (float *)psi, NULL,
                                       NULL) == BM_ERR_ARG,
          "pauli expect aliasing psi");

    // Born sampler: zero norm & NaN statevector.
    bm_qsim_c32 zpsi[8];
    memset(zpsi, 0, sizeof zpsi);
    uint32_t shots[8];
    bm_qsim_sample_params sp = {3u, 8u, 42ull, 0u, 0u};
    CHECK(bm_cpu_qsim_sample_shots_f32(zpsi, shots, &sp, NULL) == BM_ERR_RANGE,
          "born zero norm");
    zpsi[0].re = NAN;
    CHECK(bm_cpu_qsim_sample_shots_f32(zpsi, shots, &sp, NULL) ==
              BM_ERR_NONFINITE,
          "born nan state");
}

// ---------------------------------------------------------------------------
// Analytical Quantum Proofs (Bell, GHZ, Toffoli, QFT, Unitarity, Ising/Heis)
// ---------------------------------------------------------------------------

static void test_analytical_proofs_cpu(void)
{
    // 1. Bell state: H(0) -> CNOT(0, 1) on |00> => (|00> + |11>) / sqrt(2).
    {
        bm_qsim_gate g[2] = {make_gate_1q(BM_QSIM_GATE_H, 0u, 0.0f, -1),
                             make_gate_2q(BM_QSIM_GATE_CNOT, 0u, 1u, 0.0f, -1)};
        bm_qsim_c32 psi[4];
        bm_qsim_circuit_params cp = {2u, 2u, 0u, 0u, 0u};
        CHECK(bm_cpu_qsim_run_circuit_f32(NULL, psi, g, &cp, NULL) == BM_OK,
              "bell");
        const double invs = 1.0 / sqrt(2.0);
        CHECK(fabs(psi[0].re - invs) < 1e-6 && fabs(psi[0].im) < 1e-7 &&
                  fabs(psi[3].re - invs) < 1e-6 && fabs(psi[3].im) < 1e-7 &&
                  fabs(psi[1].re) < 1e-7 && fabs(psi[2].re) < 1e-7,
              "bell exact amplitudes");
    }

    // 2. 8-qubit GHZ state: (|0...0> + |1...1>) / sqrt(2).
    {
        bm_qsim_gate g[8];
        g[0] = make_gate_1q(BM_QSIM_GATE_H, 0u, 0.0f, -1);
        for (uint32_t q = 0u; q < 7u; q++) {
            g[q + 1u] = make_gate_2q(BM_QSIM_GATE_CNOT, q, q + 1u, 0.0f, -1);
        }
        bm_qsim_c32 psi[256];
        bm_qsim_circuit_params cp = {8u, 8u, 0u, 0u, 0u};
        CHECK(bm_cpu_qsim_run_circuit_f32(NULL, psi, g, &cp, NULL) == BM_OK,
              "ghz8");
        const double invs = 1.0 / sqrt(2.0);
        double err = fabs(psi[0].re - invs) + fabs(psi[255].re - invs);
        for (uint32_t i = 1u; i < 255u; i++) {
            err += fabs(psi[i].re) + fabs(psi[i].im);
        }
        CHECK(err < 1e-5, "ghz8 exact err=%.3e", err);
    }

    // 3. Toffoli exact truth table & parity with H(2) -> CCZ(0,1,2) -> H(2).
    {
        bm_qsim_gate g[3];
        memset(g, 0, sizeof g);
        g[0] = make_gate_1q(BM_QSIM_GATE_X, 0u, 0.0f, -1);
        g[1] = make_gate_1q(BM_QSIM_GATE_X, 1u, 0.0f, -1);
        g[2].kind = BM_QSIM_GATE_TOFFOLI;
        g[2].q0 = 0u;
        g[2].q1 = 1u;
        g[2].q2 = 2u;
        g[2].param_idx = -1;
        bm_qsim_c32 psi[16];
        bm_qsim_circuit_params cp = {4u, 3u, 0u, 0u, 0u};
        CHECK(bm_cpu_qsim_run_circuit_f32(NULL, psi, g, &cp, NULL) == BM_OK,
              "toffoli");
        CHECK(fabsf(psi[7].re - 1.0f) < 1e-6f && fabsf(psi[3].re) < 1e-6f,
              "toffoli |0011> -> |0111>");

        // Compare on a random 4-qubit state against H(2) -> MCPHASE(7, pi) -> H(2).
        uint64_t seed = 9001ull;
        bm_qsim_c32 in_f[16], o1[16], o2[16];
        cd ref[16];
        make_random_state(4u, &seed, in_f, ref);
        bm_qsim_circuit_params cp1 = {4u, 1u, 0u, 0u, 0u};
        CHECK(bm_cpu_qsim_run_circuit_f32(in_f, o1, &g[2], &cp1, NULL) == BM_OK,
              "toffoli rand");
        bm_qsim_c32 uh[4];
        bm_qsim_gate gh2 = make_gate_1q(BM_QSIM_GATE_H, 2u, 0.0f, -1);
        bm_qsim_gate_to_matrix_1q(&gh2, uh);
        CHECK(bm_cpu_qsim_apply_1q_f32(in_f, o2, 4u, 2u, uh, 0u) == BM_OK,
              "ccz h1");
        bm_qsim_diag_desc dd;
        memset(&dd, 0, sizeof dd);
        dd.kind = BM_QSIM_DIAG_MCPHASE;
        dd.n_qubits = 4u;
        dd.ctrl_mask = 7u;
        dd.phase = (float)PI_D;
        CHECK(bm_cpu_qsim_apply_diag_f32(o2, o2, NULL, &dd) == BM_OK, "ccz");
        CHECK(bm_cpu_qsim_apply_1q_f32(o2, o2, 4u, 2u, uh, 0u) == BM_OK,
              "ccz h2");
        double ma = 0.0;
        for (uint32_t i = 0u; i < 16u; i++) {
            double d = hypot((double)o1[i].re - o2[i].re,
                             (double)o1[i].im - o2[i].im);
            if (d > ma) ma = d;
        }
        CHECK(ma < 1e-5, "toffoli == H*CCZ*H max=%.3e", ma);
    }

    // 4. Exact analytical Quantum Fourier Transform (QFT) vs closed-form DFT!
    const uint32_t qft_ns[] = {1u, 2u, 4u, 8u, 10u};
    uint64_t seed = 12201ull;
    for (size_t ti = 0u; ti < sizeof(qft_ns) / sizeof(qft_ns[0]); ti++) {
        const uint32_t nq = qft_ns[ti];
        const uint64_t N = 1ull << nq;
        bm_qsim_c32 *in_f = (bm_qsim_c32 *)malloc((size_t)N * sizeof *in_f);
        bm_qsim_c32 *out_f = (bm_qsim_c32 *)malloc((size_t)N * sizeof *out_f);
        bm_qsim_c32 *out_nf = (bm_qsim_c32 *)malloc((size_t)N * sizeof *out_nf);
        cd *in_d = (cd *)malloc((size_t)N * sizeof *in_d);
        cd *dft_d = (cd *)malloc((size_t)N * sizeof *dft_d);
        make_random_state(nq, &seed, in_f, in_d);

        // Analytical closed-form QFT: out[k] = (1/sqrt(N)) sum_x e^{+2pi i x k / N} in[x]
        const double inv_sn = 1.0 / sqrt((double)N);
        for (uint64_t k = 0ull; k < N; k++) {
            double sr = 0.0, si = 0.0;
            for (uint64_t x = 0ull; x < N; x++) {
                const double ang = 2.0 * PI_D * (double)((x * k) % N) / (double)N;
                const double cs = cos(ang), sn = sin(ang);
                sr += in_d[x].re * cs - in_d[x].im * sn;
                si += in_d[x].re * sn + in_d[x].im * cs;
            }
            dft_d[k].re = sr * inv_sn;
            dft_d[k].im = si * inv_sn;
        }

        bm_qsim_gate gates[256];
        const uint32_t ng = build_qft_circuit(nq, gates);
        bm_qsim_circuit_params cp = {nq, ng, 0u, 0u, 0u};
        bm_qsim_circuit_params cp_nf = {nq, ng, 0u, 0u, BM_QSIM_CIRCUIT_NO_FUSE};
        CHECK(bm_cpu_qsim_run_circuit_f32(in_f, out_f, gates, &cp, NULL) ==
                  BM_OK,
              "qft fused n=%u", nq);
        CHECK(bm_cpu_qsim_run_circuit_f32(in_f, out_nf, gates, &cp_nf, NULL) ==
                  BM_OK,
              "qft unfused n=%u", nq);
        double rl1 = 0.0, ma1 = 0.0, rl2 = 0.0, ma2 = 0.0;
        rel_l2_c32_vs_cd(out_f, dft_d, (size_t)N, &rl1, &ma1);
        rel_l2_c32_vs_cd(out_nf, dft_d, (size_t)N, &rl2, &ma2);
        CHECK(rl1 < 1e-5 && rl2 < 1e-5,
              "qft analytical DFT n=%u fused=%.3e unfused=%.3e", nq, rl1, rl2);

        free(in_f);
        free(out_f);
        free(out_nf);
        free(in_d);
        free(dft_d);
    }

    // 5. Analytical Ising & Heisenberg eigenvalues.
    {
        // 2-qubit Heisenberg singlet |psi-> = (|01> - |10>)/sqrt(2), H = XX+YY+ZZ -> E = -3.0!
        bm_qsim_c32 sing[4] = {{0, 0},
                               {(float)(1.0 / sqrt(2.0)), 0},
                               {(float)(-1.0 / sqrt(2.0)), 0},
                               {0, 0}};
        bm_qsim_pauli_term heis[3] = {
            {3u, 0u, 1.0f, 0u}, // X0 X1
            {3u, 3u, 1.0f, 0u}, // Y0 Y1
            {0u, 3u, 1.0f, 0u}, // Z0 Z1
        };
        bm_qsim_pauli_params pp = {2u, 3u, 0u, 0u};
        float ev = 0.0f, tv[3] = {0};
        CHECK(bm_cpu_qsim_pauli_expect_f32(sing, heis, &pp, &ev, tv, NULL) ==
                  BM_OK,
              "heisenberg singlet");
        CHECK(fabsf(ev - (-3.0f)) < 1e-5f && fabsf(tv[0] + 1.0f) < 1e-5f &&
                  fabsf(tv[1] + 1.0f) < 1e-5f && fabsf(tv[2] + 1.0f) < 1e-5f,
              "heisenberg singlet E=%.6f", ev);

        // 8-qubit Transverse-Field Ising chain on |0...0> (E = -(n-1)J) and |+...+> (E = -n*h).
        const uint32_t nq = 8u;
        bm_qsim_pauli_term ising[15];
        const float J = 1.25f, h = 0.75f;
        uint32_t nt = 0u;
        for (uint32_t q = 0u; q + 1u < nq; q++) {
            ising[nt++] = (bm_qsim_pauli_term){
                0u, (1u << q) | (1u << (q + 1u)), -J, 0u};
        }
        for (uint32_t q = 0u; q < nq; q++) {
            ising[nt++] = (bm_qsim_pauli_term){1u << q, 0u, -h, 0u};
        }
        bm_qsim_pauli_params ip = {nq, nt, 0u, 0u};
        bm_qsim_c32 st0[256], stp[256];
        bm_cpu_qsim_init_basis_f32(st0, nq, 0u, 0u);
        float e0 = 0.0f, ep = 0.0f;
        CHECK(bm_cpu_qsim_pauli_expect_f32(st0, ising, &ip, &e0, NULL, NULL) ==
                  BM_OK,
              "ising |0>");
        CHECK(fabsf(e0 - (-7.0f * J)) < 1e-5f, "ising |0> E=%.6f", e0);

        bm_qsim_gate h_all[8];
        for (uint32_t q = 0u; q < nq; q++) {
            h_all[q] = make_gate_1q(BM_QSIM_GATE_H, q, 0.0f, -1);
        }
        bm_qsim_circuit_params hcp = {nq, nq, 0u, 0u, 0u};
        CHECK(bm_cpu_qsim_run_circuit_f32(NULL, stp, h_all, &hcp, NULL) ==
                  BM_OK,
              "ising |+> prep");
        CHECK(bm_cpu_qsim_pauli_expect_f32(stp, ising, &ip, &ep, NULL, NULL) ==
                  BM_OK,
              "ising |+>");
        CHECK(fabsf(ep - (-8.0f * h)) < 1e-5f, "ising |+> E=%.6f", ep);
    }
}

// ---------------------------------------------------------------------------
// CPU Parity: All Pillars, Parameter-Shift Rule, Central FD, & Born Chi-Squared
// ---------------------------------------------------------------------------

static void test_cpu_pillars_and_psr(void)
{
    uint64_t seed = 12210ull;

    // 1. Deep brickwork VQE circuit (n=10, depth=10): fused vs unfused vs pure-double + unitarity.
    {
        const uint32_t nq = 10u, depth = 10u;
        const uint64_t N = 1ull << nq;
        bm_qsim_c32 *in_f = (bm_qsim_c32 *)malloc((size_t)N * sizeof *in_f);
        bm_qsim_c32 *out_f = (bm_qsim_c32 *)malloc((size_t)N * sizeof *out_f);
        bm_qsim_c32 *out_nf = (bm_qsim_c32 *)malloc((size_t)N * sizeof *out_nf);
        cd *ref = (cd *)malloc((size_t)N * sizeof *ref);
        make_random_state(nq, &seed, in_f, ref);

        bm_qsim_gate gates[512];
        uint32_t ng = build_brickwork_circuit(nq, depth, &seed, gates, 0, NULL);
        // Append extra gate kinds (U2, U3, U4, S, SDG, T, TDG, X, Y, Z, RX, PHASE, CZ, SWAP, ISWAP, CRX, CRY, RXX, RYY, TOFFOLI, MCPHASE).
        bm_qsim_gate extra[16];
        memset(extra, 0, sizeof extra);
        extra[0] = make_gate_1q(BM_QSIM_GATE_X, 0u, 0.0f, -1);
        extra[1] = make_gate_1q(BM_QSIM_GATE_Y, 1u, 0.0f, -1);
        extra[2] = make_gate_1q(BM_QSIM_GATE_S, 2u, 0.0f, -1);
        extra[3] = make_gate_1q(BM_QSIM_GATE_SDG, 3u, 0.0f, -1);
        extra[4] = make_gate_1q(BM_QSIM_GATE_T, 4u, 0.0f, -1);
        extra[5] = make_gate_1q(BM_QSIM_GATE_TDG, 5u, 0.0f, -1);
        extra[6] = make_gate_1q(BM_QSIM_GATE_RX, 6u, 0.73f, -1);
        extra[7] = make_gate_1q(BM_QSIM_GATE_U3, 7u, 0.5f, -1);
        extra[7].phi = 1.1f;
        extra[7].lam = -0.8f;
        extra[8] = make_gate_2q(BM_QSIM_GATE_ISWAP, 1u, 8u, 0.0f, -1);
        extra[9] = make_gate_2q(BM_QSIM_GATE_RXX, 2u, 9u, 0.61f, -1);
        extra[10] = make_gate_2q(BM_QSIM_GATE_RYY, 3u, 7u, -0.44f, -1);
        extra[11] = make_gate_2q(BM_QSIM_GATE_CRX, 4u, 6u, 0.91f, -1);
        extra[12] = make_gate_2q(BM_QSIM_GATE_CRY, 5u, 0u, -0.37f, -1);
        extra[13].kind = BM_QSIM_GATE_U4;
        extra[13].q0 = 8u;
        extra[13].q1 = 0u;
        extra[13].param_idx = -1;
        make_haar_u4(&seed, extra[13].u);
        extra[14].kind = BM_QSIM_GATE_TOFFOLI;
        extra[14].q0 = 2u;
        extra[14].q1 = 5u;
        extra[14].q2 = 9u;
        extra[14].param_idx = -1;
        extra[15].kind = BM_QSIM_GATE_MCPHASE;
        extra[15].ctrl_mask = (1u << 0) | (1u << 3) | (1u << 6) | (1u << 9);
        extra[15].theta = 0.87f;
        extra[15].param_idx = -1;
        for (uint32_t i = 0u; i < 16u; i++) gates[ng++] = extra[i];

        ref_run_circuit(ref, nq, gates, ng);
        bm_qsim_circuit_params cp = {nq, ng, 0u, 0u, 0u};
        bm_qsim_circuit_params cp_nf = {nq, ng, 0u, 0u, BM_QSIM_CIRCUIT_NO_FUSE};
        bm_qsim_circuit_info cinfo;
        CHECK(bm_cpu_qsim_run_circuit_f32(in_f, out_f, gates, &cp, &cinfo) ==
                  BM_OK,
              "cpu circuit fused");
        CHECK(bm_cpu_qsim_run_circuit_f32(in_f, out_nf, gates, &cp_nf, NULL) ==
                  BM_OK,
              "cpu circuit unfused");
        CHECK(cinfo.n_blocks < ng / 2u, "fusion reduced passes: %u vs %u",
              cinfo.n_blocks, ng);

        double rl = 0.0, ma = 0.0, rl_nf = 0.0, ma_nf = 0.0;
        rel_l2_c32_vs_cd(out_f, ref, (size_t)N, &rl, &ma);
        rel_l2_c32_vs_cd(out_nf, ref, (size_t)N, &rl_nf, &ma_nf);
        double norm2 = 0.0;
        for (uint64_t i = 0ull; i < N; i++) {
            norm2 += (double)out_f[i].re * out_f[i].re +
                     (double)out_f[i].im * out_f[i].im;
        }
        CHECK(rl < 1e-5 && rl_nf < 1e-5,
              "cpu brickwork parity fused=%.3e unfused=%.3e", rl, rl_nf);
        CHECK(fabs(sqrt(norm2) - 1.0) < 1e-5, "unitarity norm=%.8f",
              sqrt(norm2));

        free(in_f);
        free(out_f);
        free(out_nf);
        free(ref);
    }

    // 2. Exact Adjoint Differentiation vs Quantum Parameter-Shift Rule & Central FD!
    {
        const uint32_t nq = 6u;
        const uint64_t N = 1ull << nq;
        // Include ALL 12 differentiable gate kinds + weight-tying on param 0!
        bm_qsim_gate gates[20];
        uint32_t ng = 0u;
        gates[ng++] = make_gate_1q(BM_QSIM_GATE_H, 0u, 0.0f, -1);
        gates[ng++] = make_gate_1q(BM_QSIM_GATE_RX, 0u, 0.42f, 0);
        gates[ng++] = make_gate_1q(BM_QSIM_GATE_RY, 1u, -0.71f, 1);
        gates[ng++] = make_gate_1q(BM_QSIM_GATE_RZ, 2u, 1.15f, 2);
        gates[ng++] = make_gate_1q(BM_QSIM_GATE_PHASE, 3u, 0.63f, 3);
        gates[ng++] = make_gate_2q(BM_QSIM_GATE_CNOT, 0u, 1u, 0.0f, -1);
        gates[ng++] = make_gate_2q(BM_QSIM_GATE_RXX, 1u, 2u, 0.55f, 4);
        gates[ng++] = make_gate_2q(BM_QSIM_GATE_RYY, 2u, 3u, -0.48f, 5);
        gates[ng++] = make_gate_2q(BM_QSIM_GATE_RZZ, 3u, 4u, 0.89f, 6);
        gates[ng++] = make_gate_2q(BM_QSIM_GATE_CRX, 0u, 4u, 0.37f, 7);
        gates[ng++] = make_gate_2q(BM_QSIM_GATE_CRY, 1u, 5u, -0.62f, 8);
        gates[ng++] = make_gate_2q(BM_QSIM_GATE_CRZ, 2u, 5u, 0.94f, 9);
        gates[ng++] = make_gate_2q(BM_QSIM_GATE_CPHASE, 4u, 5u, 0.51f, 10);
        bm_qsim_gate mc;
        memset(&mc, 0, sizeof mc);
        mc.kind = BM_QSIM_GATE_MCPHASE;
        mc.ctrl_mask = (1u << 0) | (1u << 2) | (1u << 4);
        mc.theta = 0.77f;
        mc.param_idx = 11;
        gates[ng++] = mc;
        // Weight-tying: second RX on qubit 5 sharing param_idx == 0!
        gates[ng++] = make_gate_1q(BM_QSIM_GATE_RX, 5u, 0.42f, 0);
        gates[ng++] = make_gate_2q(BM_QSIM_GATE_CNOT, 4u, 5u, 0.0f, -1);

        const uint32_t np = 12u;
        // Mixed X/Y/Z Hamiltonian.
        bm_qsim_pauli_term terms[8] = {
            {0u, (1u << 0) | (1u << 1), 0.7f, 0u},
            {(1u << 1) | (1u << 2), 0u, -0.5f, 0u},
            {(1u << 2) | (1u << 3), (1u << 2) | (1u << 3), 0.6f, 0u},
            {(1u << 4), (1u << 4), 0.4f, 0u},
            {(1u << 5), (1u << 0), -0.35f, 0u},
            {0u, (1u << 3) | (1u << 5), 0.8f, 0u},
            {(1u << 0) | (1u << 5), (1u << 2), 0.45f, 0u},
            {0u, 0u, 0.25f, 0u},
        };
        bm_qsim_c32 *in_f = (bm_qsim_c32 *)malloc((size_t)N * sizeof *in_f);
        cd *in_d = (cd *)malloc((size_t)N * sizeof *in_d);
        make_random_state(nq, &seed, in_f, in_d);

        float grad_f[12] = {0}, ev_f = 0.0f;
        bm_qsim_adjoint_params ap = {nq, ng, 8u, np, 0u, 0u, 0u};
        CHECK(bm_cpu_qsim_adjoint_grad_f32(in_f, NULL, gates, terms, &ev_f,
                                           grad_f, &ap, NULL) == BM_OK,
              "cpu adjoint all 12 kinds");

        // Exact Parameter-Shift Rule (2-shift for Pauli/phase generators,
        // 4-shift for controlled rotations) + central FD (h = 1/1024).
        double grad_fd[12] = {0};
        double grad_psr[12] = {0};
        cd *tmp = (cd *)malloc((size_t)N * sizeof *tmp);
        bm_qsim_gate gshift[20];
        for (uint32_t p = 0u; p < np; p++) {
            // Central FD with h = 1e-3 (exact float representable shift).
            const double hf = 1.0 / 1024.0;
            memcpy(gshift, gates, ng * sizeof(bm_qsim_gate));
            for (uint32_t i = 0u; i < ng; i++)
                if (gshift[i].param_idx == (int32_t)p)
                    gshift[i].theta = (float)((double)gates[i].theta + hf);
            memcpy(tmp, in_d, (size_t)N * sizeof(cd));
            ref_run_circuit(tmp, nq, gshift, ng);
            const double ep = ref_pauli_expect(tmp, nq, terms, 8u, NULL);

            memcpy(gshift, gates, ng * sizeof(bm_qsim_gate));
            for (uint32_t i = 0u; i < ng; i++)
                if (gshift[i].param_idx == (int32_t)p)
                    gshift[i].theta = (float)((double)gates[i].theta - hf);
            memcpy(tmp, in_d, (size_t)N * sizeof(cd));
            ref_run_circuit(tmp, nq, gshift, ng);
            const double em = ref_pauli_expect(tmp, nq, terms, 8u, NULL);
            grad_fd[p] = (ep - em) / (2.0 * hf);

            // Exact Parameter-Shift Rule!
            if (p >= 1u && p <= 6u) {
                // Standard 2-shift rule: 0.5 * (E(t + pi/2) - E(t - pi/2)).
                // (For PHASE p==3, shift is pi/2 with factor 0.5 too!)
                const double sh = 0.5 * PI_D;
                memcpy(gshift, gates, ng * sizeof(bm_qsim_gate));
                for (uint32_t i = 0u; i < ng; i++)
                    if (gshift[i].param_idx == (int32_t)p)
                        gshift[i].theta = (float)((double)gates[i].theta + sh);
                memcpy(tmp, in_d, (size_t)N * sizeof(cd));
                ref_run_circuit(tmp, nq, gshift, ng);
                const double e1 = ref_pauli_expect(tmp, nq, terms, 8u, NULL);

                memcpy(gshift, gates, ng * sizeof(bm_qsim_gate));
                for (uint32_t i = 0u; i < ng; i++)
                    if (gshift[i].param_idx == (int32_t)p)
                        gshift[i].theta = (float)((double)gates[i].theta - sh);
                memcpy(tmp, in_d, (size_t)N * sizeof(cd));
                ref_run_circuit(tmp, nq, gshift, ng);
                const double e2 = ref_pauli_expect(tmp, nq, terms, 8u, NULL);
                grad_psr[p] = 0.5 * (e1 - e2);
            } else if (p == 0u) {
                // Weight-tied param 0 (sum of 2-shift rule over each tied gate!).
                double gsum = 0.0;
                for (uint32_t gi = 0u; gi < ng; gi++) {
                    if (gates[gi].param_idx != 0) continue;
                    memcpy(gshift, gates, ng * sizeof(bm_qsim_gate));
                    gshift[gi].theta =
                        (float)((double)gates[gi].theta + 0.5 * PI_D);
                    memcpy(tmp, in_d, (size_t)N * sizeof(cd));
                    ref_run_circuit(tmp, nq, gshift, ng);
                    const double e1 = ref_pauli_expect(tmp, nq, terms, 8u, NULL);
                    gshift[gi].theta =
                        (float)((double)gates[gi].theta - 0.5 * PI_D);
                    memcpy(tmp, in_d, (size_t)N * sizeof(cd));
                    ref_run_circuit(tmp, nq, gshift, ng);
                    const double e2 = ref_pauli_expect(tmp, nq, terms, 8u, NULL);
                    gsum += 0.5 * (e1 - e2);
                }
                grad_psr[p] = gsum;
            } else if (p == 10u || p == 11u) {
                // CPHASE / MCPHASE have frequencies {0, +-1}: exact 2-shift rule!
                memcpy(gshift, gates, ng * sizeof(bm_qsim_gate));
                for (uint32_t i = 0u; i < ng; i++)
                    if (gshift[i].param_idx == (int32_t)p)
                        gshift[i].theta =
                            (float)((double)gates[i].theta + 0.5 * PI_D);
                memcpy(tmp, in_d, (size_t)N * sizeof(cd));
                ref_run_circuit(tmp, nq, gshift, ng);
                const double e1 = ref_pauli_expect(tmp, nq, terms, 8u, NULL);
                memcpy(gshift, gates, ng * sizeof(bm_qsim_gate));
                for (uint32_t i = 0u; i < ng; i++)
                    if (gshift[i].param_idx == (int32_t)p)
                        gshift[i].theta =
                            (float)((double)gates[i].theta - 0.5 * PI_D);
                memcpy(tmp, in_d, (size_t)N * sizeof(cd));
                ref_run_circuit(tmp, nq, gshift, ng);
                const double e2 = ref_pauli_expect(tmp, nq, terms, 8u, NULL);
                grad_psr[p] = 0.5 * (e1 - e2);
            } else {
                // CRX, CRY, CRZ (freqs 0, +-1/2, +-1): exact 4-shift rule!
                const double c1 = (2.0 + sqrt(2.0)) / 8.0;
                const double c2 = (2.0 - sqrt(2.0)) / 8.0;
                const double sh1 = 0.5 * PI_D, sh2 = 1.5 * PI_D;
                double es[4];
                const double shs[4] = {sh1, -sh1, sh2, -sh2};
                for (int si = 0; si < 4; si++) {
                    memcpy(gshift, gates, ng * sizeof(bm_qsim_gate));
                    for (uint32_t i = 0u; i < ng; i++)
                        if (gshift[i].param_idx == (int32_t)p)
                            gshift[i].theta =
                                (float)((double)gates[i].theta + shs[si]);
                    memcpy(tmp, in_d, (size_t)N * sizeof(cd));
                    ref_run_circuit(tmp, nq, gshift, ng);
                    es[si] = ref_pauli_expect(tmp, nq, terms, 8u, NULL);
                }
                grad_psr[p] = c1 * (es[0] - es[1]) - c2 * (es[2] - es[3]);
            }
        }
        double rl_psr = 0.0, ma_psr = 0.0, rl_fd = 0.0, ma_fd = 0.0;
        rel_l2_f32_vs_d(grad_f, grad_psr, np, &rl_psr, &ma_psr);
        rel_l2_f32_vs_d(grad_f, grad_fd, np, &rl_fd, &ma_fd);
        CHECK(rl_psr < 1e-4 && rl_fd < 1e-4,
              "adjoint vs PSR=%.3e (max=%.3e) FD=%.3e", rl_psr, ma_psr, rl_fd);

        free(in_f);
        free(in_d);
        free(tmp);
    }

    // 3. Born-rule sampler: Philox determinism + chi-squared + TV convergence.
    {
        const uint32_t nq = 4u;
        const uint32_t N = 16u;
        bm_qsim_c32 psi[16];
        cd ref[16];
        make_random_state(nq, &seed, psi, ref);
        double probs[16], z = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            probs[i] = ref[i].re * ref[i].re + ref[i].im * ref[i].im;
            z += probs[i];
        }
        for (uint32_t i = 0u; i < N; i++) probs[i] /= z;

        const uint32_t ns_lo = 4096u, ns_hi = 65536u;
        uint32_t *s1 = (uint32_t *)malloc(ns_hi * sizeof(uint32_t));
        uint32_t *s2 = (uint32_t *)malloc(ns_hi * sizeof(uint32_t));
        bm_qsim_sample_params sp_lo = {nq, ns_lo, 999ull, 0u, 0u};
        bm_qsim_sample_params sp_hi = {nq, ns_hi, 999ull, 0u, 0u};
        CHECK(bm_cpu_qsim_sample_shots_f32(psi, s1, &sp_hi, NULL) == BM_OK,
              "born hi 1");
        CHECK(bm_cpu_qsim_sample_shots_f32(psi, s2, &sp_hi, NULL) == BM_OK,
              "born hi 2");
        CHECK(memcmp(s1, s2, ns_hi * sizeof(uint32_t)) == 0,
              "born deterministic replay");

        uint32_t cnt_hi[16] = {0}, cnt_lo[16] = {0};
        for (uint32_t i = 0u; i < ns_hi; i++) {
            CHECK(s1[i] < N, "shot in range");
            cnt_hi[s1[i]]++;
        }
        CHECK(bm_cpu_qsim_sample_shots_f32(psi, s2, &sp_lo, NULL) == BM_OK,
              "born lo");
        for (uint32_t i = 0u; i < ns_lo; i++) cnt_lo[s2[i]]++;

        double chi2 = 0.0, tv_hi = 0.0, tv_lo = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            const double exp_c = probs[i] * (double)ns_hi;
            if (exp_c > 5.0) {
                const double d = (double)cnt_hi[i] - exp_c;
                chi2 += (d * d) / exp_c;
            }
            tv_hi += 0.5 * fabs((double)cnt_hi[i] / (double)ns_hi - probs[i]);
            tv_lo += 0.5 * fabs((double)cnt_lo[i] / (double)ns_lo - probs[i]);
        }
        // df = 15: critical chi2 at p=0.0001 is ~45; tv_hi should be < 0.015.
        CHECK(chi2 < 45.0 && tv_hi < 0.015 && tv_hi < tv_lo,
              "born chi2=%.2f tv_hi=%.4f tv_lo=%.4f", chi2, tv_hi, tv_lo);
        free(s1);
        free(s2);
    }
}

typedef struct cpu_tsan_arg {
    uint32_t tid;
    int failed;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *arg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)arg;
    uint64_t seed = 7000ull + (uint64_t)a->tid * 37ull;
    const uint32_t nq = 8u;
    const uint64_t N = 1ull << nq;
    bm_qsim_c32 *psi = (bm_qsim_c32 *)malloc((size_t)N * sizeof *psi);
    bm_qsim_c32 *out = (bm_qsim_c32 *)malloc((size_t)N * sizeof *out);
    cd *ref = (cd *)malloc((size_t)N * sizeof *ref);
    make_random_state(nq, &seed, psi, ref);

    bm_qsim_gate gates[128];
    uint32_t np = 0u;
    const uint32_t ng =
        build_brickwork_circuit(nq, 4u, &seed, gates, 1, &np);
    bm_qsim_pauli_term terms[4] = {
        {0u, 3u, 1.0f, 0u},
        {5u, 0u, -0.5f, 0u},
        {6u, 6u, 0.7f, 0u},
        {0u, 1u << 7, 0.3f, 0u},
    };
    bm_qsim_circuit_params cp = {nq, ng, 0u, 2u, 0u};
    bm_qsim_pauli_params pp = {nq, 4u, 2u, 0u};
    bm_qsim_sample_params sp = {nq, 256u, 100ull + a->tid, 2u, 0u};
    bm_qsim_adjoint_params ap = {nq, ng, 4u, np, 0u, 2u, 0u};
    uint32_t shots[256];
    float ev = 0.0f, grad[128];

    if (bm_cpu_qsim_run_circuit_f32(psi, out, gates, &cp, NULL) != BM_OK ||
        bm_cpu_qsim_pauli_expect_f32(out, terms, &pp, &ev, NULL, NULL) !=
            BM_OK ||
        bm_cpu_qsim_sample_shots_f32(out, shots, &sp, NULL) != BM_OK ||
        bm_cpu_qsim_adjoint_grad_f32(psi, NULL, gates, terms, &ev, grad, &ap,
                                     NULL) != BM_OK) {
        a->failed = 1;
    }
    free(psi);
    free(out);
    free(ref);
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].tid = i;
        args[i].failed = 0;
        pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].failed == 0, "cpu tsan worker %u", i);
    }
}

// ---------------------------------------------------------------------------
// Metal GPU / AUTO / CPU / HETERO / Private / Canaries / TSan Tests (qsim_hw)
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 64u ? bytes : 64u)
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> make_priv(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 64u ? bytes : 64u)
                            options:MTLResourceStorageModePrivate];
}

static void blit_copy(id<MTLCommandQueue> q, id<MTLBuffer> src,
                      id<MTLBuffer> dst, size_t bytes)
{
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:src
           sourceOffset:0u
               toBuffer:dst
      destinationOffset:0u
                   size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
}

static void check_canary_range(id<MTLBuffer> buf, size_t off, size_t doc_bytes,
                               const char *tag)
{
    const uint8_t *p = (const uint8_t *)buf.contents;
    int pre_bad = 0, post_bad = 0;
    for (size_t i = 0u; i < off; i++) {
        if (p[i] != 0xA5u) pre_bad++;
    }
    for (size_t i = off + doc_bytes; i < buf.length; i++) {
        if (p[i] != 0xA5u) post_bad++;
    }
    CHECK(pre_bad == 0 && post_bad == 0, "canary %s pre=%d post=%d", tag,
          pre_bad, post_bad);
}

static void test_gpu_parity_all_pillars(id<MTLDevice> dev,
                                        id<MTLCommandQueue> q)
{
    bm_gpu_qsim *eng = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_qsim_create((__bridge void *)dev, (__bridge void *)q,
                             BM_QSIM_GPU, &eng, msg, sizeof msg) == BM_OK,
          "create gpu: %s", msg);
    if (!eng) return;

    uint64_t seed = 12230ull;

    // 1. 1q, 2q, diag (MCPHASE, TABLE, FULL) across n_qubits = 1, 2, 10, 14.
    {
        const uint32_t nq = 10u;
        const uint64_t N = 1ull << nq;
        const size_t bytes = (size_t)N * sizeof(bm_qsim_c32);
        id<MTLBuffer> b_in = make_shared(dev, bytes);
        id<MTLBuffer> b_out = make_shared(dev, bytes);
        id<MTLBuffer> b_diag = make_shared(dev, bytes);
        cd *ref = (cd *)malloc((size_t)N * sizeof *ref);
        bm_qsim_c32 *cpu_out = (bm_qsim_c32 *)malloc(bytes);
        make_random_state(nq, &seed, (bm_qsim_c32 *)b_in.contents, ref);

        bm_qsim_c32 u1[4];
        bm_qsim_gate grx = make_gate_1q(BM_QSIM_GATE_RX, 7u, 0.91f, -1);
        bm_qsim_gate_to_matrix_1q(&grx, u1);
        CHECK(bm_cpu_qsim_apply_1q_f32((const bm_qsim_c32 *)b_in.contents,
                                       cpu_out, nq, 7u, u1, 0u) == BM_OK,
              "cpu 1q");
        CHECK(bm_gpu_qsim_apply_1q_f32(eng, (__bridge void *)b_in,
                                       (__bridge void *)b_out, nq, 7u, u1,
                                       0u) == BM_OK,
              "gpu 1q");
        double ma = 0.0;
        for (uint64_t i = 0ull; i < N; i++) {
            const bm_qsim_c32 g = ((const bm_qsim_c32 *)b_out.contents)[i];
            double d = hypot((double)g.re - cpu_out[i].re,
                             (double)g.im - cpu_out[i].im);
            if (d > ma) ma = d;
        }
        CHECK(ma < 1e-6, "gpu vs cpu 1q max=%.3e", ma);

        bm_qsim_c32 u4[16];
        make_haar_u4(&seed, u4);
        CHECK(bm_cpu_qsim_apply_2q_f32((const bm_qsim_c32 *)b_in.contents,
                                       cpu_out, nq, 2u, 9u, u4, 0u) == BM_OK,
              "cpu 2q");
        CHECK(bm_gpu_qsim_apply_2q_f32(eng, (__bridge void *)b_in,
                                       (__bridge void *)b_out, nq, 2u, 9u, u4,
                                       0u) == BM_OK,
              "gpu 2q");
        ma = 0.0;
        for (uint64_t i = 0ull; i < N; i++) {
            const bm_qsim_c32 g = ((const bm_qsim_c32 *)b_out.contents)[i];
            double d = hypot((double)g.re - cpu_out[i].re,
                             (double)g.im - cpu_out[i].im);
            if (d > ma) ma = d;
        }
        CHECK(ma < 1e-6, "gpu vs cpu 2q max=%.3e", ma);

        // Diag TABLE (3 targets + ctrl_mask) & FULL.
        bm_qsim_c32 *dp = (bm_qsim_c32 *)b_diag.contents;
        for (uint64_t i = 0ull; i < N; i++) {
            double ang = rng_sym(&seed) * PI_D;
            dp[i].re = (float)cos(ang);
            dp[i].im = (float)sin(ang);
        }
        bm_qsim_diag_desc dt;
        memset(&dt, 0, sizeof dt);
        dt.kind = BM_QSIM_DIAG_TABLE;
        dt.n_qubits = nq;
        dt.ctrl_mask = (1u << 0) | (1u << 9);
        dt.n_targets = 3u;
        dt.targets[0] = 2u;
        dt.targets[1] = 5u;
        dt.targets[2] = 7u;
        CHECK(bm_cpu_qsim_apply_diag_f32((const bm_qsim_c32 *)b_in.contents,
                                         cpu_out, dp, &dt) == BM_OK,
              "cpu diag table");
        CHECK(bm_gpu_qsim_apply_diag_f32(eng, (__bridge void *)b_in,
                                         (__bridge void *)b_out,
                                         (__bridge void *)b_diag, &dt) == BM_OK,
              "gpu diag table");
        ma = 0.0;
        for (uint64_t i = 0ull; i < N; i++) {
            const bm_qsim_c32 g = ((const bm_qsim_c32 *)b_out.contents)[i];
            double d = hypot((double)g.re - cpu_out[i].re,
                             (double)g.im - cpu_out[i].im);
            if (d > ma) ma = d;
        }
        CHECK(ma < 1e-6, "gpu vs cpu diag table max=%.3e", ma);

        dt.kind = BM_QSIM_DIAG_FULL;
        dt.ctrl_mask = 0u;
        dt.n_targets = 0u;
        CHECK(bm_cpu_qsim_apply_diag_f32((const bm_qsim_c32 *)b_in.contents,
                                         cpu_out, dp, &dt) == BM_OK,
              "cpu diag full");
        CHECK(bm_gpu_qsim_apply_diag_f32(eng, (__bridge void *)b_in,
                                         (__bridge void *)b_out,
                                         (__bridge void *)b_diag, &dt) == BM_OK,
              "gpu diag full");
        ma = 0.0;
        for (uint64_t i = 0ull; i < N; i++) {
            const bm_qsim_c32 g = ((const bm_qsim_c32 *)b_out.contents)[i];
            double d = hypot((double)g.re - cpu_out[i].re,
                             (double)g.im - cpu_out[i].im);
            if (d > ma) ma = d;
        }
        CHECK(ma < 1e-6, "gpu vs cpu diag full max=%.3e", ma);

        free(ref);
        free(cpu_out);
    }

    // 2. Fused Brickwork + QFT circuit on GPU (exercising block_small, block6_direct,
    //    block6_coalesced, and diag_batch) vs pure-double!
    const uint32_t c_ns[] = {2u, 5u, 10u, 14u};
    for (size_t ci = 0u; ci < sizeof(c_ns) / sizeof(c_ns[0]); ci++) {
        const uint32_t nq = c_ns[ci];
        const uint64_t N = 1ull << nq;
        const size_t bytes = (size_t)N * sizeof(bm_qsim_c32);
        id<MTLBuffer> b_in = make_shared(dev, bytes);
        id<MTLBuffer> b_out = make_shared(dev, bytes);
        cd *ref = (cd *)malloc((size_t)N * sizeof *ref);
        make_random_state(nq, &seed, (bm_qsim_c32 *)b_in.contents, ref);

        bm_qsim_gate gates[512];
        const uint32_t ng =
            (ci & 1u) ? build_qft_circuit(nq, gates)
                      : build_brickwork_circuit(nq, 6u, &seed, gates, 0, NULL);
        ref_run_circuit(ref, nq, gates, ng);

        bm_qsim_circuit_params cp = {nq, ng, 0u, 0u, 0u};
        bm_qsim_circuit_info cinfo;
        CHECK(bm_gpu_qsim_run_circuit_f32(eng, (__bridge void *)b_in,
                                          (__bridge void *)b_out, gates, &cp,
                                          &cinfo) == BM_OK,
              "gpu circuit n=%u", nq);
        double rl = 0.0, ma = 0.0;
        rel_l2_c32_vs_cd((const bm_qsim_c32 *)b_out.contents, ref, (size_t)N,
                         &rl, &ma);
        CHECK(rl < 1e-5, "gpu circuit parity n=%u rl=%.3e ma=%.3e", nq, rl, ma);
        free(ref);
    }

    // 3. Pauli expectation (xm==0, <32, 32..255, >=256), Born sampler (exact bit-for-bit
    //    CPU == GPU Philox parity across n=15 multi-chunk scan!), and Adjoint grad!
    {
        const uint32_t nq = 15u;
        const uint64_t N = 1ull << nq;
        const size_t bytes = (size_t)N * sizeof(bm_qsim_c32);
        id<MTLBuffer> b_psi = make_shared(dev, bytes);
        id<MTLBuffer> b_terms = make_shared(dev, 16u * sizeof(float));
        id<MTLBuffer> b_shots = make_shared(dev, 4096u * sizeof(uint32_t));
        cd *ref = (cd *)malloc((size_t)N * sizeof *ref);
        make_random_state(nq, &seed, (bm_qsim_c32 *)b_psi.contents, ref);

        bm_qsim_pauli_term terms[12] = {
            {0u, 0u, 0.5f, 0u},
            {0u, (1u << 0) | (1u << 14), 1.1f, 0u},
            {1u << 2, 0u, -0.7f, 0u},               // xm < 32
            {(1u << 1) | (1u << 4), 1u << 1, 0.9f, 0u}, // xm < 32 with Y
            {1u << 6, 1u << 6, -0.8f, 0u},          // 32 <= xm < 256
            {(1u << 5) | (1u << 7), (1u << 2) | (1u << 5), 0.6f, 0u},
            {1u << 9, 0u, 1.3f, 0u},                // xm >= 256
            {(1u << 10) | (1u << 14), (1u << 10) | (1u << 14), -0.4f, 0u},
            {(1u << 8) | (1u << 12), (1u << 8), 0.55f, 0u},
            {(1u << 13), (1u << 3) | (1u << 13), -0.65f, 0u},
            {(1u << 11) | (1u << 12) | (1u << 14), (1u << 11) | (1u << 12) | (1u << 14), 0.35f, 0u}, // ny=3
            {(1u << 0) | (1u << 8) | (1u << 14), (1u << 1) | (1u << 9), 0.25f, 0u},
        };
        double ref_t[12];
        const double ref_e = ref_pauli_expect(ref, nq, terms, 12u, ref_t);
        bm_qsim_pauli_params pp = {nq, 12u, 0u, 0u};
        float ge1 = 0.0f, ge2 = 0.0f;
        CHECK(bm_gpu_qsim_pauli_expect_f32(eng, (__bridge void *)b_psi, terms,
                                           &pp, &ge1, NULL, NULL) == BM_OK,
              "gpu pauli total");
        CHECK(bm_gpu_qsim_pauli_expect_f32(eng, (__bridge void *)b_psi, terms,
                                           &pp, &ge2, (__bridge void *)b_terms,
                                           NULL) == BM_OK,
              "gpu pauli terms");
        double rl_t = 0.0, ma_t = 0.0;
        rel_l2_f32_vs_d((const float *)b_terms.contents, ref_t, 12u, &rl_t,
                        &ma_t);
        CHECK(fabs((double)ge1 - ref_e) < 1e-5 &&
                  fabs((double)ge2 - ref_e) < 1e-5 && rl_t < 1e-5,
              "gpu pauli n=15 e1=%.3e e2=%.3e terms=%.3e",
              fabs((double)ge1 - ref_e), fabs((double)ge2 - ref_e), rl_t);

        // Born sampler on n=15 (128 blocks; also test multi-chunk scan on n=18 below).
        bm_qsim_sample_params sp = {nq, 4096u, 55555ull, 0u, 0u};
        uint32_t *cpu_shots = (uint32_t *)malloc(4096u * sizeof(uint32_t));
        CHECK(bm_cpu_qsim_sample_shots_f32((const bm_qsim_c32 *)b_psi.contents,
                                           cpu_shots, &sp, NULL) == BM_OK,
              "cpu born n=15");
        CHECK(bm_gpu_qsim_sample_shots_f32(eng, (__bridge void *)b_psi,
                                           (__bridge void *)b_shots, &sp,
                                           NULL) == BM_OK,
              "gpu born n=15");
        uint32_t mism = 0u;
        const uint32_t *gs = (const uint32_t *)b_shots.contents;
        for (uint32_t i = 0u; i < 4096u; i++) {
            if (gs[i] != cpu_shots[i]) mism++;
        }
        // Allow at most 1 boundary rounding tie across 4096 shots on 32768 bins.
        CHECK(mism <= 1u, "gpu vs cpu born n=15 mismatches=%u", mism);
        free(cpu_shots);
        free(ref);
    }

    // 4. Multi-chunk hierarchical Born scan test (n=18 => 1024 blocks > 512!).
    {
        const uint32_t nq = 18u;
        const uint64_t N = 1ull << nq;
        id<MTLBuffer> b_psi = make_shared(dev, (size_t)N * sizeof(bm_qsim_c32));
        id<MTLBuffer> b_shots = make_shared(dev, 1024u * sizeof(uint32_t));
        bm_qsim_c32 *p = (bm_qsim_c32 *)b_psi.contents;
        const float inv = (float)(1.0 / sqrt((double)N));
        for (uint64_t i = 0ull; i < N; i++) {
            p[i].re = inv;
            p[i].im = 0.0f;
        }
        bm_qsim_sample_params sp = {nq, 1024u, 77777ull, 0u, 0u};
        uint32_t cpu_shots[1024];
        bm_qsim_sample_info sinfo;
        CHECK(bm_cpu_qsim_sample_shots_f32(p, cpu_shots, &sp, NULL) == BM_OK,
              "cpu born n=18");
        CHECK(bm_gpu_qsim_sample_shots_f32(eng, (__bridge void *)b_psi,
                                           (__bridge void *)b_shots, &sp,
                                           &sinfo) == BM_OK,
              "gpu born n=18");
        CHECK(fabs(sinfo.total_prob - 1.0) < 1e-5, "born n=18 prob=%.6f",
              sinfo.total_prob);
        uint32_t mism = 0u;
        const uint32_t *gs = (const uint32_t *)b_shots.contents;
        for (uint32_t i = 0u; i < 1024u; i++) {
            if (gs[i] != cpu_shots[i]) mism++;
        }
        CHECK(mism <= 1u, "gpu vs cpu born n=18 multi-chunk mismatches=%u",
              mism);

        // GPU Born-rule negative checks: zero-norm -> BM_ERR_RANGE,
        // NaN with finite nonzero companion amplitude -> BM_ERR_NONFINITE.
        id<MTLBuffer> b_bad = make_shared(dev, 8u * sizeof(bm_qsim_c32));
        memset(b_bad.contents, 0, 8u * sizeof(bm_qsim_c32));
        bm_qsim_sample_params sp_bad = {3u, 16u, 7ull, 0u, 0u};
        CHECK(bm_gpu_qsim_sample_shots_f32(eng, (__bridge void *)b_bad,
                                           (__bridge void *)b_shots, &sp_bad,
                                           NULL) == BM_ERR_RANGE,
              "gpu born zero norm");
        ((bm_qsim_c32 *)b_bad.contents)[0].re = 1.0f;
        ((bm_qsim_c32 *)b_bad.contents)[3].re = NAN;
        CHECK(bm_gpu_qsim_sample_shots_f32(eng, (__bridge void *)b_bad,
                                           (__bridge void *)b_shots, &sp_bad,
                                           NULL) == BM_ERR_NONFINITE,
              "gpu born nan with finite companion");
    }

    // 5. Adjoint differentiation on GPU (n=2, 5, 6, 9, 10 — covering
    //    adj_block_small, partial-simdgroup adj_block6 at nb=1, coalesced
    //    adj_block6_coalesced, MCPHASE, and shared params).
    const uint32_t adj_ns[] = {2u, 5u, 6u, 9u, 10u};
    for (size_t ai = 0u; ai < sizeof(adj_ns) / sizeof(adj_ns[0]); ai++) {
        const uint32_t nq = adj_ns[ai];
        const uint64_t N = 1ull << nq;
        id<MTLBuffer> b_in = make_shared(dev, (size_t)N * sizeof(bm_qsim_c32));
        id<MTLBuffer> b_out = make_shared(dev, (size_t)N * sizeof(bm_qsim_c32));
        cd *ref = (cd *)malloc((size_t)N * sizeof *ref);
        make_random_state(nq, &seed, (bm_qsim_c32 *)b_in.contents, ref);

        bm_qsim_gate gates[256];
        uint32_t np = 0u;
        uint32_t ng = build_brickwork_circuit(nq, 4u, &seed, gates, 1, &np);
        if (nq >= 4u) {
            bm_qsim_gate mc;
            memset(&mc, 0, sizeof mc);
            mc.kind = BM_QSIM_GATE_MCPHASE;
            mc.ctrl_mask = (1u << 0) | (1u << 1) | (1u << (nq - 1u));
            mc.theta = 0.65f;
            mc.param_idx = (int32_t)(np++);
            gates[ng++] = mc;
        }
        bm_qsim_pauli_term terms[4] = {
            {0u, 1u | (1u << (nq - 1u)), 0.8f, 0u},
            {1u, 0u, -0.5f, 0u},
            {(1u << (nq - 1u)), (1u << (nq - 1u)), 0.6f, 0u},
            {0u, 0u, 0.2f, 0u},
        };
        id<MTLBuffer> b_grad = make_shared(dev, (size_t)np * sizeof(float));
        float *cpu_grad = (float *)malloc((size_t)np * sizeof(float));
        double *cpu_grad_d = (double *)malloc((size_t)np * sizeof(double));
        float ce = 0.0f, ge = 0.0f;
        bm_qsim_adjoint_params ap = {nq, ng, 4u, np, 0u, 0u, 0u};
        CHECK(bm_cpu_qsim_adjoint_grad_f32((const bm_qsim_c32 *)b_in.contents,
                                           NULL, gates, terms, &ce, cpu_grad,
                                           &ap, NULL) == BM_OK,
              "cpu adj n=%u", nq);
        CHECK(bm_gpu_qsim_adjoint_grad_f32(eng, (__bridge void *)b_in,
                                           (__bridge void *)b_out, gates, terms,
                                           &ge, (__bridge void *)b_grad, &ap,
                                           NULL) == BM_OK,
              "gpu adj n=%u", nq);
        for (uint32_t i = 0u; i < np; i++) cpu_grad_d[i] = (double)cpu_grad[i];
        double rl = 0.0, ma = 0.0;
        rel_l2_f32_vs_d((const float *)b_grad.contents, cpu_grad_d, np, &rl,
                        &ma);
        CHECK(rl < 1e-4 && fabs((double)ge - (double)ce) < 1e-5,
              "gpu vs cpu adj n=%u rl=%.3e de=%.3e", nq, rl,
              fabs((double)ge - (double)ce));
        // Also test adjoint with NO_FUSE, psi_in == NULL, and in-place psi_out == psi_in!
        bm_qsim_adjoint_params ap_nf = {nq, ng, 4u, np, 0u, 0u,
                                        BM_QSIM_CIRCUIT_NO_FUSE};
        float ge_nf = 0.0f;
        CHECK(bm_gpu_qsim_adjoint_grad_f32(eng, (__bridge void *)b_in, NULL,
                                           gates, terms, &ge_nf,
                                           (__bridge void *)b_grad, &ap_nf,
                                           NULL) == BM_OK,
              "gpu adj no_fuse n=%u", nq);
        rel_l2_f32_vs_d((const float *)b_grad.contents, cpu_grad_d, np, &rl,
                        &ma);
        CHECK(rl < 1e-4 && fabs((double)ge_nf - (double)ce) < 1e-5,
              "gpu adj no_fuse parity n=%u rl=%.3e", nq, rl);
        // psi_in == NULL (|0...0>) parity vs CPU:
        CHECK(bm_cpu_qsim_adjoint_grad_f32(NULL, NULL, gates, terms, &ce,
                                           cpu_grad, &ap, NULL) == BM_OK,
              "cpu adj |0> n=%u", nq);
        CHECK(bm_gpu_qsim_adjoint_grad_f32(eng, NULL, (__bridge void *)b_out,
                                           gates, terms, &ge,
                                           (__bridge void *)b_grad, &ap,
                                           NULL) == BM_OK,
              "gpu adj |0> n=%u", nq);
        for (uint32_t i = 0u; i < np; i++) cpu_grad_d[i] = (double)cpu_grad[i];
        rel_l2_f32_vs_d((const float *)b_grad.contents, cpu_grad_d, np, &rl,
                        &ma);
        CHECK(rl < 1e-4 && fabs((double)ge - (double)ce) < 1e-5,
              "gpu adj |0> parity n=%u rl=%.3e", nq, rl);
        free(cpu_grad);
        free(cpu_grad_d);
        free(ref);
    }

    bm_gpu_qsim_free(eng);
}

static void test_private_buffer_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_qsim *eng_gpu = NULL, *eng_auto = NULL, *eng_cpu = NULL,
                *eng_het = NULL;
    char msg[256] = {0};
    bm_gpu_qsim_create((__bridge void *)dev, (__bridge void *)q, BM_QSIM_GPU,
                       &eng_gpu, msg, sizeof msg);
    bm_gpu_qsim_create((__bridge void *)dev, (__bridge void *)q, BM_QSIM_AUTO,
                       &eng_auto, msg, sizeof msg);
    bm_gpu_qsim_create((__bridge void *)dev, (__bridge void *)q, BM_QSIM_CPU,
                       &eng_cpu, msg, sizeof msg);
    bm_gpu_qsim_create((__bridge void *)dev, (__bridge void *)q, BM_QSIM_HETERO,
                       &eng_het, msg, sizeof msg);
    if (!eng_gpu || !eng_auto || !eng_cpu || !eng_het) return;

    // 1. Minimal n_qubits = 1 AND n_qubits = 2 MUST succeed on MTLStorageModePrivate
    //    under BOTH BM_QSIM_GPU and BM_QSIM_AUTO (zero CPU shortcut!).
    bm_gpu_qsim *priv_ok[2] = {eng_gpu, eng_auto};
    for (int ei = 0; ei < 2; ei++) {
        bm_gpu_qsim *e = priv_ok[ei];
        for (uint32_t nq = 1u; nq <= 2u; nq++) {
            const uint64_t N = 1ull << nq;
            const size_t pb = (size_t)N * sizeof(bm_qsim_c32);
            id<MTLBuffer> sh_in = make_shared(dev, pb);
            id<MTLBuffer> sh_rd = make_shared(dev, pb);
            id<MTLBuffer> p_in = make_priv(dev, pb);
            id<MTLBuffer> p_out = make_priv(dev, pb);
            id<MTLBuffer> p_diag = make_priv(dev, pb);
            id<MTLBuffer> p_term = make_priv(dev, 16u);
            id<MTLBuffer> p_shots = make_priv(dev, 64u);
            id<MTLBuffer> p_grad = make_priv(dev, 16u);

            bm_qsim_c32 *pi = (bm_qsim_c32 *)sh_in.contents;
            for (uint64_t i = 0ull; i < N; i++) {
                pi[i].re = (i == 0ull) ? 1.0f : 0.0f;
                pi[i].im = 0.0f;
            }
            blit_copy(q, sh_in, p_in, pb);
            blit_copy(q, sh_in, p_diag, pb);

            bm_qsim_c32 uh[4];
            bm_qsim_gate gh = make_gate_1q(BM_QSIM_GATE_H, 0u, 0.0f, -1);
            bm_qsim_gate_to_matrix_1q(&gh, uh);
            CHECK(bm_gpu_qsim_apply_1q_f32(e, (__bridge void *)p_in,
                                           (__bridge void *)p_out, nq, 0u, uh,
                                           0u) == BM_OK,
                  "priv 1q ei=%d nq=%u", ei, nq);
            blit_copy(q, p_out, sh_rd, pb);
            CHECK(fabsf(((bm_qsim_c32 *)sh_rd.contents)[0].re -
                        (float)(1.0 / sqrt(2.0))) < 1e-5f,
                  "priv 1q result ei=%d nq=%u", ei, nq);

            if (nq >= 2u) {
                bm_qsim_c32 uc[16];
                bm_qsim_gate gc = make_gate_2q(BM_QSIM_GATE_CNOT, 0u, 1u, 0.0f, -1);
                bm_qsim_gate_to_matrix_2q(&gc, uc);
                CHECK(bm_gpu_qsim_apply_2q_f32(e, (__bridge void *)p_out,
                                               (__bridge void *)p_out, nq, 0u,
                                               1u, uc, 0u) == BM_OK,
                      "priv 2q ei=%d", ei);
            }
            bm_qsim_diag_desc dd;
            memset(&dd, 0, sizeof dd);
            dd.kind = BM_QSIM_DIAG_FULL;
            dd.n_qubits = nq;
            CHECK(bm_gpu_qsim_apply_diag_f32(e, (__bridge void *)p_in,
                                             (__bridge void *)p_out,
                                             (__bridge void *)p_diag, &dd) ==
                      BM_OK,
                  "priv diag ei=%d nq=%u", ei, nq);

            bm_qsim_gate gr = make_gate_1q(BM_QSIM_GATE_RY, 0u, 0.7f, 0);
            bm_qsim_circuit_params cp = {nq, 1u, 0u, 0u, 0u};
            CHECK(bm_gpu_qsim_run_circuit_f32(e, (__bridge void *)p_in,
                                              (__bridge void *)p_out, &gr, &cp,
                                              NULL) == BM_OK,
                  "priv circuit ei=%d nq=%u", ei, nq);

            bm_qsim_pauli_term pt = {0u, 1u, 1.0f, 0u};
            bm_qsim_pauli_params pp = {nq, 1u, 0u, 0u};
            float ev = 0.0f;
            CHECK(bm_gpu_qsim_pauli_expect_f32(e, (__bridge void *)p_out, &pt,
                                               &pp, &ev, (__bridge void *)p_term,
                                               NULL) == BM_OK,
                  "priv pauli ei=%d nq=%u", ei, nq);

            bm_qsim_sample_params sp = {nq, 16u, 123ull, 0u, 0u};
            CHECK(bm_gpu_qsim_sample_shots_f32(e, (__bridge void *)p_out,
                                               (__bridge void *)p_shots, &sp,
                                               NULL) == BM_OK,
                  "priv born ei=%d nq=%u", ei, nq);

            bm_qsim_adjoint_params ap = {nq, 1u, 1u, 1u, 0u, 0u, 0u};
            CHECK(bm_gpu_qsim_adjoint_grad_f32(
                      e, (__bridge void *)p_in, (__bridge void *)p_out, &gr,
                      &pt, &ev, (__bridge void *)p_grad, &ap, NULL) == BM_OK,
                  "priv adjoint ei=%d nq=%u", ei, nq);
        }
    }

    // 2. Full-slot MTLStorageModePrivate rejection under BM_QSIM_CPU and BM_QSIM_HETERO.
    bm_gpu_qsim *priv_rej[2] = {eng_cpu, eng_het};
    const uint32_t nq = 4u;
    const size_t pb = (size_t)(1ull << nq) * sizeof(bm_qsim_c32);
    id<MTLBuffer> sh1 = make_shared(dev, pb);
    id<MTLBuffer> sh2 = make_shared(dev, pb);
    id<MTLBuffer> sh3 = make_shared(dev, pb);
    id<MTLBuffer> pr1 = make_priv(dev, pb);
    bm_qsim_c32 u1[4] = {{1, 0}, {0, 0}, {0, 0}, {1, 0}};
    bm_qsim_c32 u2[16];
    memset(u2, 0, sizeof u2);
    u2[0].re = u2[5].re = u2[10].re = u2[15].re = 1.0f;
    bm_qsim_diag_desc dd;
    memset(&dd, 0, sizeof dd);
    dd.kind = BM_QSIM_DIAG_FULL;
    dd.n_qubits = nq;
    bm_qsim_gate gr = make_gate_1q(BM_QSIM_GATE_RY, 0u, 0.5f, 0);
    bm_qsim_circuit_params cp = {nq, 1u, 0u, 0u, 0u};
    bm_qsim_pauli_term pt = {0u, 1u, 1.0f, 0u};
    bm_qsim_pauli_params pp = {nq, 1u, 0u, 0u};
    bm_qsim_sample_params sp = {nq, 16u, 1ull, 0u, 0u};
    bm_qsim_adjoint_params ap = {nq, 1u, 1u, 1u, 0u, 0u, 0u};
    float ev = 0.0f;

    for (int ei = 0; ei < 2; ei++) {
        bm_gpu_qsim *r = priv_rej[ei];
        // apply_1q: slots 0, 1
        for (int sl = 0; sl < 2; sl++) {
            CHECK(bm_gpu_qsim_apply_1q_f32(
                      r, (__bridge void *)(sl == 0 ? pr1 : sh1),
                      (__bridge void *)(sl == 1 ? pr1 : sh2), nq, 0u, u1,
                      0u) == BM_ERR_ARG,
                  "rej 1q ei=%d sl=%d", ei, sl);
            CHECK(bm_gpu_qsim_apply_2q_f32(
                      r, (__bridge void *)(sl == 0 ? pr1 : sh1),
                      (__bridge void *)(sl == 1 ? pr1 : sh2), nq, 0u, 1u, u2,
                      0u) == BM_ERR_ARG,
                  "rej 2q ei=%d sl=%d", ei, sl);
            CHECK(bm_gpu_qsim_run_circuit_f32(
                      r, (__bridge void *)(sl == 0 ? pr1 : sh1),
                      (__bridge void *)(sl == 1 ? pr1 : sh2), &gr, &cp,
                      NULL) == BM_ERR_ARG,
                  "rej circuit ei=%d sl=%d", ei, sl);
            CHECK(bm_gpu_qsim_pauli_expect_f32(
                      r, (__bridge void *)(sl == 0 ? pr1 : sh1), &pt, &pp, &ev,
                      (__bridge void *)(sl == 1 ? pr1 : sh2),
                      NULL) == BM_ERR_ARG,
                  "rej pauli ei=%d sl=%d", ei, sl);
            CHECK(bm_gpu_qsim_sample_shots_f32(
                      r, (__bridge void *)(sl == 0 ? pr1 : sh1),
                      (__bridge void *)(sl == 1 ? pr1 : sh2), &sp,
                      NULL) == BM_ERR_ARG,
                  "rej born ei=%d sl=%d", ei, sl);
        }
        // apply_diag: slots 0, 1, 2
        for (int sl = 0; sl < 3; sl++) {
            CHECK(bm_gpu_qsim_apply_diag_f32(
                      r, (__bridge void *)(sl == 0 ? pr1 : sh1),
                      (__bridge void *)(sl == 1 ? pr1 : sh2),
                      (__bridge void *)(sl == 2 ? pr1 : sh3), &dd) == BM_ERR_ARG,
                  "rej diag ei=%d sl=%d", ei, sl);
            CHECK(bm_gpu_qsim_adjoint_grad_f32(
                      r, (__bridge void *)(sl == 0 ? pr1 : sh1),
                      (__bridge void *)(sl == 1 ? pr1 : sh2), &gr, &pt, &ev,
                      (__bridge void *)(sl == 2 ? pr1 : sh3), &ap,
                      NULL) == BM_ERR_ARG,
                  "rej adj ei=%d sl=%d", ei, sl);
        }
    }

    bm_gpu_qsim_free(eng_gpu);
    bm_gpu_qsim_free(eng_auto);
    bm_gpu_qsim_free(eng_cpu);
    bm_gpu_qsim_free(eng_het);
}

static void test_hetero_extreme_splits(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_qsim *eng = NULL;
    char msg[256] = {0};
    bm_gpu_qsim_create((__bridge void *)dev, (__bridge void *)q, BM_QSIM_HETERO,
                       &eng, msg, sizeof msg);
    if (!eng) return;

    uint64_t seed = 12250ull;
    const float splits[3] = {0.01f, 0.99f, 0.0f};
    const uint32_t nq = 14u;
    const uint64_t N = 1ull << nq;
    const size_t pb = (size_t)N * sizeof(bm_qsim_c32);

    id<MTLBuffer> b_in = make_shared(dev, pb);
    id<MTLBuffer> b_out = make_shared(dev, pb);
    id<MTLBuffer> b_terms = make_shared(dev, 8u * sizeof(float));
    id<MTLBuffer> b_shots = make_shared(dev, 1024u * sizeof(uint32_t));
    cd *in_d = (cd *)malloc((size_t)N * sizeof *in_d);
    cd *ref_c = (cd *)malloc((size_t)N * sizeof *ref_c);
    make_random_state(nq, &seed, (bm_qsim_c32 *)b_in.contents, in_d);

    bm_qsim_gate gates[512];
    const uint32_t ng = build_brickwork_circuit(nq, 6u, &seed, gates, 0, NULL);
    memcpy(ref_c, in_d, (size_t)N * sizeof *ref_c);
    ref_run_circuit(ref_c, nq, gates, ng);

    bm_qsim_pauli_term terms[8] = {
        {0u, (1u << 0) | (1u << 13), 1.0f, 0u},
        {1u << 1, 0u, -0.5f, 0u},
        {1u << 6, 1u << 6, 0.8f, 0u},
        {(1u << 9) | (1u << 12), (1u << 9), -0.6f, 0u},
        {1u << 13, 1u << 13, 0.4f, 0u},
        {(1u << 3) | (1u << 10), (1u << 10), 0.7f, 0u},
        {0u, (1u << 5) | (1u << 11), -0.3f, 0u},
        {0u, 0u, 0.25f, 0u},
    };
    double ref_t[8];
    const double ref_e = ref_pauli_expect(ref_c, nq, terms, 8u, ref_t);

    bm_qsim_circuit_params cp = {nq, ng, 0u, 0u, 0u};
    bm_qsim_pauli_params pp = {nq, 8u, 0u, 0u};
    bm_qsim_sample_params sp = {nq, 1024u, 88888ull, 0u, 0u};
    uint32_t cpu_shots[1024];

    for (int si = 0; si < 3; si++) {
        CHECK(bm_gpu_qsim_set_split(eng, splits[si]) == BM_OK, "set_split");
        CHECK(bm_gpu_qsim_run_circuit_f32(eng, (__bridge void *)b_in,
                                          (__bridge void *)b_out, gates, &cp,
                                          NULL) == BM_OK,
              "hetero circuit split=%.2f", splits[si]);
        double rl = 0.0, ma = 0.0;
        rel_l2_c32_vs_cd((const bm_qsim_c32 *)b_out.contents, ref_c, (size_t)N,
                         &rl, &ma);
        CHECK(rl < 1e-5, "hetero circuit split=%.2f rl=%.3e", splits[si], rl);

        float ev = 0.0f;
        CHECK(bm_gpu_qsim_pauli_expect_f32(eng, (__bridge void *)b_out, terms,
                                           &pp, &ev, (__bridge void *)b_terms,
                                           NULL) == BM_OK,
              "hetero pauli split=%.2f", splits[si]);
        double rl_t = 0.0, ma_t = 0.0;
        rel_l2_f32_vs_d((const float *)b_terms.contents, ref_t, 8u, &rl_t,
                        &ma_t);
        CHECK(fabs((double)ev - ref_e) < 1e-5 && rl_t < 1e-5,
              "hetero pauli split=%.2f de=%.3e rl_t=%.3e", splits[si],
              fabs((double)ev - ref_e), rl_t);

        CHECK(bm_cpu_qsim_sample_shots_f32((const bm_qsim_c32 *)b_out.contents,
                                           cpu_shots, &sp, NULL) == BM_OK,
              "cpu shots ref");
        CHECK(bm_gpu_qsim_sample_shots_f32(eng, (__bridge void *)b_out,
                                           (__bridge void *)b_shots, &sp,
                                           NULL) == BM_OK,
              "hetero born split=%.2f", splits[si]);
        uint32_t mism = 0u;
        const uint32_t *gs = (const uint32_t *)b_shots.contents;
        for (uint32_t i = 0u; i < 1024u; i++) {
            if (gs[i] != cpu_shots[i]) mism++;
        }
        CHECK(mism <= 1u, "hetero born split=%.2f mism=%u", splits[si], mism);

        // Hetero apply_1q, apply_2q, and apply_diag parity under extreme splits!
        bm_qsim_c32 u1[4], u4[16];
        bm_qsim_gate g1 = make_gate_1q(BM_QSIM_GATE_RY, 11u, 0.83f, -1);
        bm_qsim_gate_to_matrix_1q(&g1, u1);
        make_haar_u4(&seed, u4);
        bm_qsim_c32 *c1 = (bm_qsim_c32 *)malloc(pb);
        CHECK(bm_cpu_qsim_apply_1q_f32((const bm_qsim_c32 *)b_in.contents, c1,
                                       nq, 11u, u1, 0u) == BM_OK,
              "cpu 1q ref");
        CHECK(bm_gpu_qsim_apply_1q_f32(eng, (__bridge void *)b_in,
                                       (__bridge void *)b_out, nq, 11u, u1,
                                       0u) == BM_OK,
              "hetero 1q split=%.2f", splits[si]);
        double m1 = 0.0;
        for (uint64_t i = 0ull; i < N; i++) {
            const bm_qsim_c32 g = ((const bm_qsim_c32 *)b_out.contents)[i];
            double d = hypot((double)g.re - c1[i].re, (double)g.im - c1[i].im);
            if (d > m1) m1 = d;
        }
        CHECK(m1 < 1e-6, "hetero 1q split=%.2f max=%.3e", splits[si], m1);

        CHECK(bm_cpu_qsim_apply_2q_f32((const bm_qsim_c32 *)b_in.contents, c1,
                                       nq, 2u, 12u, u4, 0u) == BM_OK,
              "cpu 2q ref");
        CHECK(bm_gpu_qsim_apply_2q_f32(eng, (__bridge void *)b_in,
                                       (__bridge void *)b_out, nq, 2u, 12u, u4,
                                       0u) == BM_OK,
              "hetero 2q split=%.2f", splits[si]);
        double m2 = 0.0;
        for (uint64_t i = 0ull; i < N; i++) {
            const bm_qsim_c32 g = ((const bm_qsim_c32 *)b_out.contents)[i];
            double d = hypot((double)g.re - c1[i].re, (double)g.im - c1[i].im);
            if (d > m2) m2 = d;
        }
        CHECK(m2 < 1e-6, "hetero 2q split=%.2f max=%.3e", splits[si], m2);

        bm_qsim_diag_desc md;
        memset(&md, 0, sizeof md);
        md.kind = BM_QSIM_DIAG_MCPHASE;
        md.n_qubits = nq;
        md.ctrl_mask = (1u << 1) | (1u << 7) | (1u << 13);
        md.phase = 1.13f;
        CHECK(bm_cpu_qsim_apply_diag_f32((const bm_qsim_c32 *)b_in.contents, c1,
                                         NULL, &md) == BM_OK,
              "cpu diag ref");
        CHECK(bm_gpu_qsim_apply_diag_f32(eng, (__bridge void *)b_in,
                                         (__bridge void *)b_out, NULL, &md) ==
                  BM_OK,
              "hetero diag split=%.2f", splits[si]);
        double m3 = 0.0;
        for (uint64_t i = 0ull; i < N; i++) {
            const bm_qsim_c32 g = ((const bm_qsim_c32 *)b_out.contents)[i];
            double d = hypot((double)g.re - c1[i].re, (double)g.im - c1[i].im);
            if (d > m3) m3 = d;
        }
        CHECK(m3 < 1e-6, "hetero diag split=%.2f max=%.3e", splits[si], m3);
        free(c1);
    }

    // Shape-key change recalibration check under adaptive split (0.0f): n=15.
    {
        const uint32_t nq2 = 15u;
        const uint64_t N2 = 1ull << nq2;
        id<MTLBuffer> b2 = make_shared(dev, (size_t)N2 * sizeof(bm_qsim_c32));
        bm_qsim_gate qft2[256];
        const uint32_t ng2 = build_qft_circuit(nq2, qft2);
        bm_qsim_circuit_params cp2 = {nq2, ng2, 0u, 0u, 0u};
        CHECK(bm_gpu_qsim_run_circuit_f32(eng, NULL, (__bridge void *)b2, qft2,
                                          &cp2, NULL) == BM_OK,
              "hetero shape-key change qft n=15");
        // QFT|0> = uniform 1/sqrt(N2) on every amplitude!
        const float inv = (float)(1.0 / sqrt((double)N2));
        const bm_qsim_c32 *p = (const bm_qsim_c32 *)b2.contents;
        double ma = 0.0;
        for (uint64_t i = 0ull; i < N2; i++) {
            double d = hypot((double)p[i].re - inv, (double)p[i].im);
            if (d > ma) ma = d;
        }
        CHECK(ma < 1e-5, "hetero qft|0> n=15 uniform max=%.3e", ma);
    }

    free(in_d);
    free(ref_c);
    bm_gpu_qsim_free(eng);
}

static void test_encode_chaining_and_canaries(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    bm_gpu_qsim *eng = NULL;
    char msg[256] = {0};
    bm_gpu_qsim_create((__bridge void *)dev, (__bridge void *)q, BM_QSIM_GPU,
                       &eng, msg, sizeof msg);
    if (!eng) return;

    // Chain ALL 7 public _encode APIs inside ONE MTLCommandBuffer with off = 8u
    // and 0xA5 guard canaries placed immediately before off and immediately at
    // off + documented_bytes on EVERY output buffer!
    const size_t off = 8u;
    const uint32_t nq = 6u;
    const uint64_t N = 1ull << nq;
    const size_t pb = (size_t)N * sizeof(bm_qsim_c32);
    const uint32_t n_terms = 4u;
    const uint32_t n_shots = 64u;
    const uint32_t n_params = 4u;

    id<MTLBuffer> b_in = make_shared(dev, off + pb + 64u);
    id<MTLBuffer> b_1q = make_shared(dev, off + pb + 64u);
    id<MTLBuffer> b_2q = make_shared(dev, off + pb + 64u);
    id<MTLBuffer> b_dg = make_shared(dev, off + pb + 64u);
    id<MTLBuffer> b_cir = make_shared(dev, off + pb + 64u);
    id<MTLBuffer> b_pexp = make_shared(dev, off + 4u + 64u);
    id<MTLBuffer> b_ptrm = make_shared(dev, off + n_terms * 4u + 64u);
    id<MTLBuffer> b_psum = make_shared(dev, off + BM_QSIM_SUMMARY_FLOATS * 4u + 64u);
    id<MTLBuffer> b_shot = make_shared(dev, off + n_shots * 4u + 64u);
    id<MTLBuffer> b_ssum = make_shared(dev, off + BM_QSIM_SUMMARY_FLOATS * 4u + 64u);
    id<MTLBuffer> b_aout = make_shared(dev, off + pb + 64u);
    id<MTLBuffer> b_aexp = make_shared(dev, off + 4u + 64u);
    id<MTLBuffer> b_agrd = make_shared(dev, off + n_params * 4u + 64u);
    id<MTLBuffer> b_asum = make_shared(dev, off + BM_QSIM_SUMMARY_FLOATS * 4u + 64u);

    id<MTLBuffer> outs[] = {b_1q,   b_2q,   b_dg,   b_cir,  b_pexp,
                            b_ptrm, b_psum, b_shot, b_ssum, b_aout,
                            b_aexp, b_agrd, b_asum};
    for (size_t i = 0u; i < sizeof(outs) / sizeof(outs[0]); i++) {
        memset(outs[i].contents, 0xA5, outs[i].length);
    }
    memset((uint8_t *)b_in.contents + off, 0, pb);
    ((bm_qsim_c32 *)((uint8_t *)b_in.contents + off))[0].re = 1.0f;

    bm_qsim_c32 uh[4], uc[16];
    bm_qsim_gate gh = make_gate_1q(BM_QSIM_GATE_H, 0u, 0.0f, -1);
    bm_qsim_gate gc = make_gate_2q(BM_QSIM_GATE_CNOT, 0u, 1u, 0.0f, -1);
    bm_qsim_gate_to_matrix_1q(&gh, uh);
    bm_qsim_gate_to_matrix_2q(&gc, uc);

    bm_qsim_diag_desc dd;
    memset(&dd, 0, sizeof dd);
    dd.kind = BM_QSIM_DIAG_MCPHASE;
    dd.n_qubits = nq;
    dd.ctrl_mask = 3u;
    dd.phase = 0.5f;

    bm_qsim_gate ag[5] = {
        make_gate_1q(BM_QSIM_GATE_RY, 0u, 0.4f, 0),
        make_gate_1q(BM_QSIM_GATE_RZ, 1u, 0.7f, 1),
        make_gate_2q(BM_QSIM_GATE_RXX, 0u, 2u, 0.5f, 2),
        make_gate_2q(BM_QSIM_GATE_CRZ, 1u, 3u, -0.3f, 3),
        make_gate_2q(BM_QSIM_GATE_CNOT, 2u, 4u, 0.0f, -1),
    };
    bm_qsim_pauli_term terms[4] = {
        {0u, 1u, 0.8f, 0u},
        {2u, 0u, -0.4f, 0u},
        {5u, 5u, 0.6f, 0u},
        {0u, 1u << 4, 0.3f, 0u},
    };
    bm_qsim_circuit_params cp = {nq, 5u, 0u, 0u, 0u};
    bm_qsim_pauli_params pp = {nq, n_terms, 0u, 0u};
    bm_qsim_sample_params sp = {nq, n_shots, 12222ull, 0u, 0u};
    bm_qsim_adjoint_params ap = {nq, 5u, n_terms, n_params, 0u, 0u, 0u};

    // Negative _encode checks BEFORE opening the live command buffer:
    id<MTLCommandBuffer> cb_bad = [q commandBuffer];
    CHECK(bm_gpu_qsim_apply_1q_f32_encode(eng, (__bridge void *)cb_bad,
                                          (__bridge void *)b_in, 4u,
                                          (__bridge void *)b_1q, off, nq, 0u,
                                          uh) == BM_ERR_ARG,
          "encode misaligned complex64 off=4u");
    CHECK(bm_gpu_qsim_pauli_expect_f32_encode(
              eng, (__bridge void *)cb_bad, (__bridge void *)b_cir, off, terms,
              (__bridge void *)b_pexp, off, (__bridge void *)b_pexp, off, NULL,
              0u, &pp) == BM_ERR_ARG,
          "encode overlap expect & term_out");

    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_qsim_apply_1q_f32_encode(eng, (__bridge void *)cb,
                                          (__bridge void *)b_in, off,
                                          (__bridge void *)b_1q, off, nq, 0u,
                                          uh) == BM_OK,
          "enc 1q");
    CHECK(bm_gpu_qsim_apply_2q_f32_encode(eng, (__bridge void *)cb,
                                          (__bridge void *)b_1q, off,
                                          (__bridge void *)b_2q, off, nq, 0u,
                                          1u, uc) == BM_OK,
          "enc 2q");
    CHECK(bm_gpu_qsim_apply_diag_f32_encode(eng, (__bridge void *)cb,
                                            (__bridge void *)b_2q, off,
                                            (__bridge void *)b_dg, off, NULL,
                                            0u, &dd) == BM_OK,
          "enc diag");
    CHECK(bm_gpu_qsim_run_circuit_f32_encode(eng, (__bridge void *)cb,
                                             (__bridge void *)b_dg, off,
                                             (__bridge void *)b_cir, off, ag,
                                             &cp) == BM_OK,
          "enc circuit");
    CHECK(bm_gpu_qsim_pauli_expect_f32_encode(
              eng, (__bridge void *)cb, (__bridge void *)b_cir, off, terms,
              (__bridge void *)b_pexp, off, (__bridge void *)b_ptrm, off,
              (__bridge void *)b_psum, off, &pp) == BM_OK,
          "enc pauli");
    CHECK(bm_gpu_qsim_sample_shots_f32_encode(
              eng, (__bridge void *)cb, (__bridge void *)b_cir, off,
              (__bridge void *)b_shot, off, (__bridge void *)b_ssum, off,
              &sp) == BM_OK,
          "enc born");
    CHECK(bm_gpu_qsim_adjoint_grad_f32_encode(
              eng, (__bridge void *)cb, (__bridge void *)b_dg, off,
              (__bridge void *)b_aout, off, ag, terms, (__bridge void *)b_aexp,
              off, (__bridge void *)b_agrd, off, (__bridge void *)b_asum, off,
              &ap) == BM_OK,
          "enc adjoint");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "chained CB completed");

    check_canary_range(b_1q, off, pb, "1q");
    check_canary_range(b_2q, off, pb, "2q");
    check_canary_range(b_dg, off, pb, "diag");
    check_canary_range(b_cir, off, pb, "circuit");
    check_canary_range(b_pexp, off, 4u, "pauli exp");
    check_canary_range(b_ptrm, off, n_terms * 4u, "pauli terms");
    check_canary_range(b_psum, off, BM_QSIM_SUMMARY_FLOATS * 4u, "pauli sum");
    check_canary_range(b_shot, off, n_shots * 4u, "born shots");
    check_canary_range(b_ssum, off, BM_QSIM_SUMMARY_FLOATS * 4u, "born sum");
    check_canary_range(b_aout, off, pb, "adj psi_out");
    check_canary_range(b_aexp, off, 4u, "adj exp");
    check_canary_range(b_agrd, off, n_params * 4u, "adj grad");
    check_canary_range(b_asum, off, BM_QSIM_SUMMARY_FLOATS * 4u, "adj sum");

    // Verify chained pauli expectation matches adjoint expectation!
    const float pe = *(const float *)((const uint8_t *)b_pexp.contents + off);
    const float ae = *(const float *)((const uint8_t *)b_aexp.contents + off);
    CHECK(isfinite(pe) && fabsf(pe - ae) < 1e-5f,
          "chained pauli == adjoint exp: %.6f vs %.6f", pe, ae);

    bm_gpu_qsim_free(eng);
}

typedef struct gpu_tsan_arg {
    bm_gpu_qsim *eng_gpu;
    bm_gpu_qsim *eng_het;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    uint32_t tid;
    int failed;
} gpu_tsan_arg;

static void *gpu_tsan_worker(void *arg)
{
    @autoreleasepool {
        gpu_tsan_arg *a = (gpu_tsan_arg *)arg;
        const uint32_t nq = 10u;
        const uint64_t N = 1ull << nq;
        const size_t pb = (size_t)N * sizeof(bm_qsim_c32);
        id<MTLBuffer> b_in = make_shared(a->dev, pb);
        id<MTLBuffer> b_out = make_shared(a->dev, pb);
        id<MTLBuffer> b_sh = make_shared(a->dev, 256u * sizeof(uint32_t));
        id<MTLBuffer> b_gr = make_shared(a->dev, 128u * sizeof(float));
        uint64_t seed = 66000ull + (uint64_t)a->tid * 101ull;
        cd *ref = (cd *)malloc((size_t)N * sizeof *ref);
        make_random_state(nq, &seed, (bm_qsim_c32 *)b_in.contents, ref);
        free(ref);

        bm_qsim_gate gates[128];
        uint32_t np = 0u;
        const uint32_t ng =
            build_brickwork_circuit(nq, 3u, &seed, gates, 1, &np);
        bm_qsim_pauli_term terms[4] = {
            {0u, 3u, 1.0f, 0u},
            {5u, 0u, -0.5f, 0u},
            {1u << 8, 1u << 8, 0.7f, 0u},
            {0u, 1u << 9, 0.3f, 0u},
        };
        bm_qsim_circuit_params cp = {nq, ng, 0u, 2u, 0u};
        bm_qsim_pauli_params pp = {nq, 4u, 2u, 0u};
        bm_qsim_sample_params sp = {nq, 256u, 50ull + a->tid, 2u, 0u};
        bm_qsim_adjoint_params ap = {nq, ng, 4u, np, 0u, 2u, 0u};
        float ev = 0.0f;

        if (bm_gpu_qsim_run_circuit_f32(a->eng_het, (__bridge void *)b_in,
                                        (__bridge void *)b_out, gates, &cp,
                                        NULL) != BM_OK ||
            bm_gpu_qsim_pauli_expect_f32(a->eng_het, (__bridge void *)b_out,
                                         terms, &pp, &ev, NULL, NULL) !=
                BM_OK ||
            bm_gpu_qsim_sample_shots_f32(a->eng_het, (__bridge void *)b_out,
                                         (__bridge void *)b_sh, &sp, NULL) !=
                BM_OK ||
            bm_gpu_qsim_adjoint_grad_f32(a->eng_gpu, (__bridge void *)b_in,
                                         NULL, gates, terms, &ev,
                                         (__bridge void *)b_gr, &ap, NULL) !=
                BM_OK) {
            a->failed = 1;
            return NULL;
        }
        id<MTLCommandBuffer> cb = [a->q commandBuffer];
        if (bm_gpu_qsim_run_circuit_f32_encode(
                a->eng_gpu, (__bridge void *)cb, (__bridge void *)b_in, 0u,
                (__bridge void *)b_out, 0u, gates, &cp) != BM_OK ||
            bm_gpu_qsim_sample_shots_f32_encode(
                a->eng_gpu, (__bridge void *)cb, (__bridge void *)b_out, 0u,
                (__bridge void *)b_sh, 0u, NULL, 0u, &sp) != BM_OK) {
            a->failed = 1;
            return NULL;
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            a->failed = 1;
        }
    }
    return NULL;
}

static void test_gpu_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_qsim *eng_gpu = NULL, *eng_het = NULL;
    char msg[256] = {0};
    bm_gpu_qsim_create((__bridge void *)dev, (__bridge void *)q, BM_QSIM_GPU,
                       &eng_gpu, msg, sizeof msg);
    bm_gpu_qsim_create((__bridge void *)dev, (__bridge void *)q, BM_QSIM_HETERO,
                       &eng_het, msg, sizeof msg);
    if (!eng_gpu || !eng_het) return;
    bm_gpu_qsim_set_split(eng_het, 0.5f);

    pthread_t th[4];
    gpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].eng_gpu = eng_gpu;
        args[i].eng_het = eng_het;
        args[i].dev = dev;
        args[i].q = q;
        args[i].tid = i;
        args[i].failed = 0;
        pthread_create(&th[i], NULL, gpu_tsan_worker, &args[i]);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].failed == 0, "gpu tsan worker %u failed", i);
    }

    bm_gpu_qsim_free(eng_gpu);
    bm_gpu_qsim_free(eng_het);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc > 1 && strcmp(argv[1], "hw") == 0) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "no Metal device\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            test_gpu_parity_all_pillars(dev, q);
            test_private_buffer_matrix(dev, q);
            test_hetero_extreme_splits(dev, q);
            test_encode_chaining_and_canaries(dev, q);
            test_gpu_tsan_stress(dev, q);
            printf("test_qsim hw: %s (failures=%d)\n",
                   g_failures == 0 ? "PASS" : "FAIL", g_failures);
            return g_failures == 0 ? 0 : 1;
        }

        test_validation();
        test_analytical_proofs_cpu();
        test_cpu_pillars_and_psr();
        test_cpu_tsan_stress();
        printf("test_qsim cpu: %s (failures=%d)\n",
               g_failures == 0 ? "PASS" : "FAIL", g_failures);
        return g_failures == 0 ? 0 : 1;
    }
}
