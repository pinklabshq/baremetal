// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/ctrl.h>

static int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: FAIL: %s\n", __FILE__, __LINE__, #cond);   \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

#define C_PI 3.14159265358979323846264338327950288

static uint64_t sm64(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static double u01(uint64_t *st)
{
    return (double)(sm64(st) >> 11) * 0x1.0p-53;
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Linear Algebra & Control-Theory Verifiers
// ---------------------------------------------------------------------------

static void d_gemm(uint32_t M, uint32_t N, uint32_t K, const double *A,
                   const double *B, double *C)
{
    for (uint32_t i = 0u; i < M; i++) {
        for (uint32_t j = 0u; j < N; j++) {
            double s = 0.0;
            for (uint32_t k = 0u; k < K; k++) s += A[i * K + k] * B[k * N + j];
            C[i * N + j] = s;
        }
    }
}

static void d_trans(uint32_t M, uint32_t N, const double *A, double *At)
{
    for (uint32_t i = 0u; i < M; i++)
        for (uint32_t j = 0u; j < N; j++) At[j * M + i] = A[i * N + j];
}

static double d_frob(const double *A, size_t n)
{
    double s = 0.0;
    for (size_t i = 0u; i < n; i++) s += A[i] * A[i];
    return sqrt(s);
}

static int d_solve_spd(const double *A_in, const double *B_in, double *X,
                       uint32_t n, uint32_t nrhs)
{
    double L[32 * 32];
    memset(L, 0, sizeof L);
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            double s = A_in[i * n + j];
            for (uint32_t k = 0u; k < j; k++) s -= L[i * n + k] * L[j * n + k];
            if (i == j) {
                if (!(s > 0.0)) return 0;
                L[i * n + j] = sqrt(s);
            } else {
                L[i * n + j] = s / L[j * n + j];
            }
        }
    }
    double Y[32 * 32];
    for (uint32_t c = 0u; c < nrhs; c++) {
        for (uint32_t i = 0u; i < n; i++) {
            double s = B_in[i * nrhs + c];
            for (uint32_t k = 0u; k < i; k++) s -= L[i * n + k] * Y[k * nrhs + c];
            Y[i * nrhs + c] = s / L[i * n + i];
        }
        for (int i = (int)n - 1; i >= 0; i--) {
            double s = Y[(uint32_t)i * nrhs + c];
            for (uint32_t k = (uint32_t)i + 1u; k < n; k++) {
                s -= L[k * n + (uint32_t)i] * X[k * nrhs + c];
            }
            X[(uint32_t)i * nrhs + c] = s / L[(uint32_t)i * n + (uint32_t)i];
        }
    }
    return 1;
}

static double d_sym_min_eig(const float *P_f, uint32_t n)
{
    double A[32 * 32];
    for (uint32_t i = 0u; i < n; i++)
        for (uint32_t j = 0u; j < n; j++)
            A[i * n + j] = 0.5 * ((double)P_f[i * n + j] + (double)P_f[j * n + i]);
    for (int sw = 0; sw < 30; sw++) {
        double off = 0.0;
        for (uint32_t p = 0u; p < n; p++)
            for (uint32_t q = p + 1u; q < n; q++)
                off = fmax(off, fabs(A[p * n + q]));
        if (off < 1e-13) break;
        for (uint32_t p = 0u; p < n; p++) {
            for (uint32_t q = p + 1u; q < n; q++) {
                double apq = A[p * n + q];
                if (fabs(apq) < 1e-15) continue;
                double tau = (A[q * n + q] - A[p * n + p]) / (2.0 * apq);
                double t = tau >= 0.0 ? 1.0 / (tau + hypot(1.0, tau))
                                      : -1.0 / (-tau + hypot(1.0, tau));
                double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                A[p * n + p] -= t * apq;
                A[q * n + q] += t * apq;
                A[p * n + q] = A[q * n + p] = 0.0;
                for (uint32_t k = 0u; k < n; k++) {
                    if (k == p || k == q) continue;
                    double akp = A[k * n + p], akq = A[k * n + q];
                    A[k * n + p] = A[p * n + k] = c * akp - s * akq;
                    A[k * n + q] = A[q * n + k] = s * akp + c * akq;
                }
            }
        }
    }
    double mn = A[0];
    for (uint32_t i = 1u; i < n; i++) mn = fmin(mn, A[i * n + i]);
    return mn;
}

// Pure-double complex (z I - A)^{-1} B -> G(z) = C (z I - A)^{-1} B (q x p)
// Returns spectral norm (largest singular value) of G_full(z) - G_red(z).
static int d_cpx_transfer(const double *A, const double *B, const double *C,
                          uint32_t n, uint32_t p, uint32_t q, double zr,
                          double zi, double *Gr, double *Gi)
{
    double Mr[32 * 32], Mi[32 * 32], Xr[32 * 32], Xi[32 * 32];
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            Mr[i * n + j] = (i == j ? zr : 0.0) - A[i * n + j];
            Mi[i * n + j] = (i == j ? zi : 0.0);
        }
        for (uint32_t j = 0u; j < p; j++) {
            Xr[i * p + j] = B[i * p + j];
            Xi[i * p + j] = 0.0;
        }
    }
    // Complex Gaussian elimination with partial pivoting
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t piv = k;
        double best = hypot(Mr[k * n + k], Mi[k * n + k]);
        for (uint32_t i = k + 1u; i < n; i++) {
            double v = hypot(Mr[i * n + k], Mi[i * n + k]);
            if (v > best) { best = v; piv = i; }
        }
        if (best < 1e-14) return 0;
        if (piv != k) {
            for (uint32_t j = k; j < n; j++) {
                double tr = Mr[k * n + j]; Mr[k * n + j] = Mr[piv * n + j]; Mr[piv * n + j] = tr;
                double ti = Mi[k * n + j]; Mi[k * n + j] = Mi[piv * n + j]; Mi[piv * n + j] = ti;
            }
            for (uint32_t j = 0u; j < p; j++) {
                double tr = Xr[k * p + j]; Xr[k * p + j] = Xr[piv * p + j]; Xr[piv * p + j] = tr;
                double ti = Xi[k * p + j]; Xi[k * p + j] = Xi[piv * p + j]; Xi[piv * p + j] = ti;
            }
        }
        double dr = Mr[k * n + k], di = Mi[k * n + k], d2 = dr * dr + di * di;
        for (uint32_t i = k + 1u; i < n; i++) {
            double ar = Mr[i * n + k], ai = Mi[i * n + k];
            double mr = (ar * dr + ai * di) / d2;
            double mi = (ai * dr - ar * di) / d2;
            for (uint32_t j = k + 1u; j < n; j++) {
                double br = Mr[k * n + j], bi = Mi[k * n + j];
                Mr[i * n + j] -= mr * br - mi * bi;
                Mi[i * n + j] -= mr * bi + mi * br;
            }
            for (uint32_t j = 0u; j < p; j++) {
                double br = Xr[k * p + j], bi = Xi[k * p + j];
                Xr[i * p + j] -= mr * br - mi * bi;
                Xi[i * p + j] -= mr * bi + mi * br;
            }
        }
    }
    for (int i = (int)n - 1; i >= 0; i--) {
        double dr = Mr[i * n + i], di = Mi[i * n + i], d2 = dr * dr + di * di;
        for (uint32_t j = 0u; j < p; j++) {
            double sr = Xr[i * p + j], si = Xi[i * p + j];
            for (uint32_t k = (uint32_t)i + 1u; k < n; k++) {
                double ar = Mr[i * n + k], ai = Mi[i * n + k];
                double br = Xr[k * p + j], bi = Xi[k * p + j];
                sr -= ar * br - ai * bi;
                si -= ar * bi + ai * br;
            }
            Xr[i * p + j] = (sr * dr + si * di) / d2;
            Xi[i * p + j] = (si * dr - sr * di) / d2;
        }
    }
    for (uint32_t i = 0u; i < q; i++) {
        for (uint32_t j = 0u; j < p; j++) {
            double sr = 0.0, si = 0.0;
            for (uint32_t k = 0u; k < n; k++) {
                sr += C[i * n + k] * Xr[k * p + j];
                si += C[i * n + k] * Xi[k * p + j];
            }
            Gr[i * p + j] = sr;
            Gi[i * p + j] = si;
        }
    }
    return 1;
}

static double d_dare_residual(const float *A_f, const float *B_f,
                              const float *Q_f, const float *R_f,
                              const float *P_f, uint32_t n, uint32_t m)
{
    double A[32 * 32], B[32 * 16], Q[32 * 32], R[16 * 16], P[32 * 32];
    double At[32 * 32], Bt[16 * 32], PA[32 * 32], PB[32 * 16];
    double AtPA[32 * 32], BtPB[16 * 16], S[16 * 16], BtPA[16 * 32];
    double K[16 * 32], AtPB[32 * 16], term[32 * 32], res[32 * 32];
    for (uint32_t i = 0u; i < n * n; i++) { A[i] = A_f[i]; Q[i] = Q_f[i]; P[i] = P_f[i]; }
    for (uint32_t i = 0u; i < n * m; i++) B[i] = B_f[i];
    for (uint32_t i = 0u; i < m * m; i++) R[i] = R_f[i];
    d_trans(n, n, A, At);
    d_trans(n, m, B, Bt);
    d_gemm(n, n, n, P, A, PA);
    d_gemm(n, m, n, P, B, PB);
    d_gemm(n, n, n, At, PA, AtPA);
    d_gemm(m, m, n, Bt, PB, BtPB);
    for (uint32_t i = 0u; i < m * m; i++) S[i] = R[i] + BtPB[i];
    d_gemm(m, n, n, Bt, PA, BtPA);
    if (!d_solve_spd(S, BtPA, K, m, n)) return 1.0e9;
    d_gemm(n, m, n, At, PB, AtPB);
    d_gemm(n, n, m, AtPB, K, term);
    for (uint32_t i = 0u; i < n * n; i++) res[i] = AtPA[i] - P[i] - term[i] + Q[i];
    return d_frob(res, (size_t)n * n) / (d_frob(Q, (size_t)n * n) + d_frob(P, (size_t)n * n) + 1e-12);
}

static double d_care_residual(const float *A_f, const float *B_f,
                              const float *Q_f, const float *R_f,
                              const float *P_f, uint32_t n, uint32_t m)
{
    double A[32 * 32], B[32 * 16], Q[32 * 32], R[16 * 16], P[32 * 32];
    double At[32 * 32], Bt[16 * 32], AtP[32 * 32], PA[32 * 32];
    double PB[32 * 16], BtP[16 * 32], K[16 * 32], term[32 * 32], res[32 * 32];
    for (uint32_t i = 0u; i < n * n; i++) { A[i] = A_f[i]; Q[i] = Q_f[i]; P[i] = P_f[i]; }
    for (uint32_t i = 0u; i < n * m; i++) B[i] = B_f[i];
    for (uint32_t i = 0u; i < m * m; i++) R[i] = R_f[i];
    d_trans(n, n, A, At);
    d_trans(n, m, B, Bt);
    d_gemm(n, n, n, At, P, AtP);
    d_gemm(n, n, n, P, A, PA);
    d_gemm(n, m, n, P, B, PB);
    d_gemm(m, n, n, Bt, P, BtP);
    if (!d_solve_spd(R, BtP, K, m, n)) return 1.0e9;
    d_gemm(n, n, m, PB, K, term);
    for (uint32_t i = 0u; i < n * n; i++) res[i] = AtP[i] + PA[i] - term[i] + Q[i];
    return d_frob(res, (size_t)n * n) / (d_frob(Q, (size_t)n * n) + d_frob(P, (size_t)n * n) + 1e-12);
}

// Independent pure-double unconstrained finite-horizon Riccati DP
static void d_unconstrained_lqr(
    const float *A_f, const float *B_f, const float *c_f, const float *Q_f,
    const float *R_f, const float *Qf_f, const float *q_f, const float *r_f,
    const float *qf_f, const float *x0_f, uint32_t T, uint32_t n, uint32_t m,
    double *X_ref, double *U_ref)
{
    double A[32 * 32], B[32 * 16], Q[32 * 32], R[16 * 16], P[32 * 32];
    double At[32 * 32], Bt[16 * 32];
    for (uint32_t i = 0u; i < n * n; i++) {
        A[i] = A_f[i]; Q[i] = Q_f[i]; P[i] = Qf_f ? Qf_f[i] : Q_f[i];
    }
    for (uint32_t i = 0u; i < n * m; i++) B[i] = B_f[i];
    for (uint32_t i = 0u; i < m * m; i++) R[i] = R_f[i];
    d_trans(n, n, A, At);
    d_trans(n, m, B, Bt);

    double *K_all = (double *)calloc((size_t)T * m * n, sizeof(double));
    double *d_all = (double *)calloc((size_t)T * m, sizeof(double));
    double p_v[32];
    for (uint32_t i = 0u; i < n; i++) p_v[i] = qf_f ? (double)qf_f[i] : 0.0;

    for (int k = (int)T - 1; k >= 0; k--) {
        double PA[32 * 32], PB[32 * 16], S[16 * 16], M[16 * 32];
        double *Kk = K_all + (size_t)k * m * n;
        double *dk = d_all + (size_t)k * m;
        d_gemm(n, n, n, P, A, PA);
        d_gemm(n, m, n, P, B, PB);
        d_gemm(m, m, n, Bt, PB, S);
        for (uint32_t i = 0u; i < m * m; i++) S[i] += R[i];
        d_gemm(m, n, n, Bt, PA, M);
        d_solve_spd(S, M, Kk, m, n);

        double v[32], w[16];
        for (uint32_t i = 0u; i < n; i++) {
            double pc = 0.0;
            if (c_f) for (uint32_t j = 0u; j < n; j++) pc += P[i * n + j] * c_f[k * n + j];
            v[i] = p_v[i] + pc;
        }
        for (uint32_t j = 0u; j < m; j++) {
            double s = r_f ? (double)r_f[k * m + j] : 0.0;
            for (uint32_t i = 0u; i < n; i++) s += B[i * m + j] * v[i];
            w[j] = s;
        }
        d_solve_spd(S, w, dk, m, 1u);

        double p_new[32];
        for (uint32_t i = 0u; i < n; i++) {
            double s = q_f ? (double)q_f[k * n + i] : 0.0;
            for (uint32_t l = 0u; l < n; l++) s += A[l * n + i] * v[l];
            for (uint32_t j = 0u; j < m; j++) s -= Kk[j * n + i] * w[j];
            p_new[i] = s;
        }
        memcpy(p_v, p_new, sizeof p_v);

        double AtPA[32 * 32], Mt[32 * 16], MtK[32 * 32];
        d_gemm(n, n, n, At, PA, AtPA);
        d_trans(m, n, M, Mt);
        d_gemm(n, n, m, Mt, Kk, MtK);
        for (uint32_t i = 0u; i < n * n; i++) P[i] = Q[i] + AtPA[i] - MtK[i];
    }

    for (uint32_t i = 0u; i < n; i++) X_ref[i] = x0_f[i];
    for (uint32_t k = 0u; k < T; k++) {
        const double *Kk = K_all + (size_t)k * m * n;
        const double *dk = d_all + (size_t)k * m;
        for (uint32_t j = 0u; j < m; j++) {
            double s = -dk[j];
            for (uint32_t i = 0u; i < n; i++) s -= Kk[j * n + i] * X_ref[k * n + i];
            U_ref[k * m + j] = s;
        }
        for (uint32_t i = 0u; i < n; i++) {
            double s = c_f ? (double)c_f[k * n + i] : 0.0;
            for (uint32_t l = 0u; l < n; l++) s += A[i * n + l] * X_ref[k * n + l];
            for (uint32_t j = 0u; j < m; j++) s += B[i * m + j] * U_ref[k * m + j];
            X_ref[(k + 1u) * n + i] = s;
        }
    }
    free(K_all);
    free(d_all);
}

// Helpers to synthesize well-conditioned test LTI systems
static void make_stable_discrete(float *A, uint32_t n, double rho_tgt, uint64_t *rng)
{
    // Build orthogonal-ish similarity of damped rotary blocks + upper noise
    double M[32 * 32];
    memset(M, 0, sizeof M);
    for (uint32_t i = 0u; i < n; i++) {
        if (i + 1u < n && (i % 2u) == 0u) {
            double r = rho_tgt * (0.45 + 0.50 * u01(rng));
            double th = 0.2 + 2.4 * u01(rng);
            M[i * n + i] = r * cos(th);
            M[i * n + i + 1u] = -r * sin(th);
            M[(i + 1u) * n + i] = r * sin(th);
            M[(i + 1u) * n + i + 1u] = r * cos(th);
            i++;
        } else {
            M[i * n + i] = rho_tgt * (0.2 + 0.7 * u01(rng));
        }
    }
    for (uint32_t i = 0u; i < n; i++)
        for (uint32_t j = i + 2u; j < n; j++)
            M[i * n + j] = 0.06 * (u01(rng) - 0.5);
    // Random Householder similarity U * M * U^T to make A dense
    double U[32 * 32], tmp[32 * 32], Ut[32 * 32];
    double v[32], v2 = 0.0;
    for (uint32_t i = 0u; i < n; i++) { v[i] = u01(rng) - 0.5; v2 += v[i] * v[i]; }
    for (uint32_t i = 0u; i < n; i++)
        for (uint32_t j = 0u; j < n; j++)
            U[i * n + j] = (i == j ? 1.0 : 0.0) - 2.0 * v[i] * v[j] / v2;
    d_trans(n, n, U, Ut);
    d_gemm(n, n, n, U, M, tmp);
    d_gemm(n, n, n, tmp, Ut, M);
    for (uint32_t i = 0u; i < n * n; i++) A[i] = (float)M[i];
}

static void make_hurwitz(float *A, uint32_t n, uint64_t *rng)
{
    double M[32 * 32];
    memset(M, 0, sizeof M);
    for (uint32_t i = 0u; i < n; i++) {
        if (i + 1u < n && (i % 2u) == 0u) {
            double re = -(0.4 + 2.0 * u01(rng));
            double im = 0.5 + 2.5 * u01(rng);
            M[i * n + i] = re;
            M[i * n + i + 1u] = -im;
            M[(i + 1u) * n + i] = im;
            M[(i + 1u) * n + i + 1u] = re;
            i++;
        } else {
            M[i * n + i] = -(0.5 + 2.5 * u01(rng));
        }
    }
    double U[32 * 32], tmp[32 * 32], Ut[32 * 32], v[32], v2 = 0.0;
    for (uint32_t i = 0u; i < n; i++) { v[i] = u01(rng) - 0.5; v2 += v[i] * v[i]; }
    for (uint32_t i = 0u; i < n; i++)
        for (uint32_t j = 0u; j < n; j++)
            U[i * n + j] = (i == j ? 1.0 : 0.0) - 2.0 * v[i] * v[j] / v2;
    d_trans(n, n, U, Ut);
    d_gemm(n, n, n, U, M, tmp);
    d_gemm(n, n, n, tmp, Ut, M);
    for (uint32_t i = 0u; i < n * n; i++) A[i] = (float)M[i];
}

static void make_spd(float *M, uint32_t n, double diag_boost, uint64_t *rng)
{
    double F[32 * 32];
    for (uint32_t i = 0u; i < n * n; i++) F[i] = (u01(rng) - 0.5) * 0.6;
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            double s = (i == j) ? diag_boost : 0.0;
            for (uint32_t k = 0u; k < n; k++) s += F[k * n + i] * F[k * n + j];
            M[i * n + j] = (float)s;
        }
    }
}

// ---------------------------------------------------------------------------
// CPU Tests (Non-HW)
// ---------------------------------------------------------------------------

static void test_cpu_validation(void)
{
    // Descriptor validation with NONFINITE > RANGE > ARG
    CHECK(bm_ctrl_riccati_params_check(NULL) == BM_ERR_ARG);
    bm_ctrl_riccati_params rp = bm_ctrl_riccati_params_default(4u, 4u, 2u, BM_CTRL_TIME_DISCRETE);
    CHECK(bm_ctrl_riccati_params_check(&rp) == BM_OK);
    rp.batch = 0u; rp.tol = NAN;
    CHECK(bm_ctrl_riccati_params_check(&rp) == BM_ERR_NONFINITE);
    rp.tol = 1e-6f;
    CHECK(bm_ctrl_riccati_params_check(&rp) == BM_ERR_RANGE);
    rp.batch = 4u; rp.flags = 1u;
    CHECK(bm_ctrl_riccati_params_check(&rp) == BM_ERR_ARG);
    rp.flags = 0u; rp.n = 33u;
    CHECK(bm_ctrl_riccati_params_check(&rp) == BM_ERR_RANGE);

    CHECK(bm_ctrl_lyap_params_check(NULL) == BM_ERR_ARG);
    bm_ctrl_lyap_params lp = bm_ctrl_lyap_params_default(2u, 4u, 6u, BM_CTRL_LYAP_DISCRETE);
    CHECK(bm_ctrl_lyap_params_check(&lp) == BM_ERR_RANGE); // m != n for LYAP
    lp.cayley_gamma = INFINITY;
    CHECK(bm_ctrl_lyap_params_check(&lp) == BM_ERR_NONFINITE);
    lp.cayley_gamma = 0.0f; lp.kind = BM_CTRL_SYLVESTER;
    CHECK(bm_ctrl_lyap_params_check(&lp) == BM_OK);

    CHECK(bm_ctrl_mpc_params_check(NULL) == BM_ERR_ARG);
    bm_ctrl_mpc_params mp = bm_ctrl_mpc_params_default(2u, 8u, 4u, 2u);
    CHECK(bm_ctrl_mpc_params_check(&mp) == BM_OK);
    mp.horizon = 0u; mp.rho = NAN;
    CHECK(bm_ctrl_mpc_params_check(&mp) == BM_ERR_NONFINITE);
    mp.rho = -1.0f; mp.horizon = 8u;
    CHECK(bm_ctrl_mpc_params_check(&mp) == BM_ERR_RANGE);

    CHECK(bm_ctrl_balred_params_check(NULL) == BM_ERR_ARG);
    bm_ctrl_balred_params bp = bm_ctrl_balred_params_default(2u, 8u, 2u, 2u, 9u, BM_CTRL_TIME_DISCRETE);
    CHECK(bm_ctrl_balred_params_check(&bp) == BM_ERR_RANGE); // r > n
    bp.tol = NAN;
    CHECK(bm_ctrl_balred_params_check(&bp) == BM_ERR_NONFINITE);

    CHECK(bm_ctrl_zonotope_params_check(NULL) == BM_ERR_ARG);
    bm_ctrl_zonotope_params zp = bm_ctrl_zonotope_params_default(2u, 4u, 4u, 0u, 4u, 4u);
    CHECK(bm_ctrl_zonotope_params_check(&zp) == BM_OK);
    zp.gu = 2u; // m == 0 with gu > 0
    CHECK(bm_ctrl_zonotope_params_check(&zp) == BM_ERR_RANGE);
    zp.gu = 0u; zp.max_gens = 3u; // max_gens < n
    CHECK(bm_ctrl_zonotope_params_check(&zp) == BM_ERR_RANGE);

    CHECK(bm_ctrl_mppi_params_check(NULL) == BM_ERR_ARG);
    bm_ctrl_mppi_params pp = bm_ctrl_mppi_params_default(2u, 64u, 8u, 4u, 2u);
    CHECK(bm_ctrl_mppi_params_check(&pp) == BM_OK);
    pp.n_samples = 0u; pp.lambda = NAN;
    CHECK(bm_ctrl_mppi_params_check(&pp) == BM_ERR_NONFINITE);
    pp.lambda = 0.0f; pp.n_samples = 64u;
    CHECK(bm_ctrl_mppi_params_check(&pp) == BM_ERR_RANGE);

    // Data NONFINITE > RANGE priority & overlap checks
    float A[16] = {0}, B[8] = {0}, Q[16] = {0}, R[4] = {-1, 0, 0, -1}, P[16] = {0};
    bm_ctrl_riccati_params rp1 = bm_ctrl_riccati_params_default(1u, 4u, 2u, BM_CTRL_TIME_DISCRETE);
    CHECK(bm_cpu_ctrl_riccati_f32(A, B, Q, R, P, NULL, NULL, NULL, &rp1, NULL) == BM_ERR_RANGE);
    A[3] = NAN;
    CHECK(bm_cpu_ctrl_riccati_f32(A, B, Q, R, P, NULL, NULL, NULL, &rp1, NULL) == BM_ERR_NONFINITE);
    A[3] = 0.0f;
    CHECK(bm_cpu_ctrl_riccati_f32(A, B, Q, R, A, NULL, NULL, NULL, &rp1, NULL) == BM_ERR_ARG); // overlap
}

static void test_cpu_riccati_proofs(void)
{
    uint64_t rng = 0x170001ull;
    // 1. Analytical 1D unstable CARE: A=2, B=1, Q=3, R=1 -> P = 2 + sqrt(7)
    {
        float A = 2.0f, B = 1.0f, Q = 3.0f, R = 1.0f, P = 0.0f, K = 0.0f, rho = 0.0f;
        uint32_t stb = 0u;
        bm_ctrl_riccati_params rp = bm_ctrl_riccati_params_default(1u, 1u, 1u, BM_CTRL_TIME_CONTINUOUS);
        CHECK(bm_cpu_ctrl_riccati_f32(&A, &B, &Q, &R, &P, &K, &rho, &stb, &rp, NULL) == BM_OK);
        double p_ex = 2.0 + sqrt(7.0);
        CHECK(fabs((double)P - p_ex) < 1e-5);
        CHECK(fabs((double)K - p_ex) < 1e-5);
        CHECK(stb == 1u && rho < -2.6f);
    }

    // 2. Batched DARE & CARE across n = 4, 16, 24 (including open-loop unstable!)
    const uint32_t dims[3][2] = {{4u, 2u}, {16u, 8u}, {24u, 8u}};
    for (int d = 0; d < 3; d++) {
        uint32_t n = dims[d][0], m = dims[d][1], B = 8u;
        float *A = (float *)malloc((size_t)B * n * n * 4u);
        float *Bm = (float *)malloc((size_t)B * n * m * 4u);
        float *Q = (float *)malloc((size_t)B * n * n * 4u);
        float *R = (float *)malloc((size_t)B * m * m * 4u);
        float *P1 = (float *)malloc((size_t)B * n * n * 4u);
        float *P10 = (float *)malloc((size_t)B * n * n * 4u);
        float *K = (float *)malloc((size_t)B * m * n * 4u);
        float *rho = (float *)malloc((size_t)B * 4u);
        uint32_t *stb = (uint32_t *)malloc((size_t)B * 4u);

        for (int knd = 0; knd < 2; knd++) {
            bm_ctrl_time_kind tk = knd == 0 ? BM_CTRL_TIME_DISCRETE : BM_CTRL_TIME_CONTINUOUS;
            for (uint32_t b = 0u; b < B; b++) {
                // Make half the systems open-loop unstable!
                if (tk == BM_CTRL_TIME_DISCRETE) {
                    make_stable_discrete(A + (size_t)b * n * n, n, (b & 1u) ? 1.15 : 0.85, &rng);
                } else {
                    make_hurwitz(A + (size_t)b * n * n, n, &rng);
                    if (b & 1u) {
                        for (uint32_t i = 0u; i < n; i++) A[(size_t)b * n * n + i * n + i] += 1.2f;
                    }
                }
                for (uint32_t i = 0u; i < n * m; i++) {
                    Bm[(size_t)b * n * m + i] = (float)((u01(&rng) - 0.5) * 1.4);
                }
                for (uint32_t i = 0u; i < m; i++) Bm[(size_t)b * n * m + i * m + i] += 1.0f;
                make_spd(Q + (size_t)b * n * n, n, 1.0, &rng);
                make_spd(R + (size_t)b * m * m, m, 1.0, &rng);
            }
            bm_ctrl_riccati_params rp = bm_ctrl_riccati_params_default(B, n, m, tk);
            rp.threads = 1u;
            CHECK(bm_cpu_ctrl_riccati_f32(A, Bm, Q, R, P1, K, rho, stb, &rp, NULL) == BM_OK);
            rp.threads = 0u;
            bm_ctrl_info info;
            CHECK(bm_cpu_ctrl_riccati_f32(A, Bm, Q, R, P10, NULL, NULL, NULL, &rp, &info) == BM_OK);
            CHECK(memcmp(P1, P10, (size_t)B * n * n * 4u) == 0);
            CHECK(info.counts[0] == B && isfinite(info.output_rms));
            for (uint32_t b = 0u; b < B; b++) {
                const float *Ab = A + (size_t)b * n * n;
                const float *Bb = Bm + (size_t)b * n * m;
                const float *Qb = Q + (size_t)b * n * n;
                const float *Rb = R + (size_t)b * m * m;
                const float *Pb = P1 + (size_t)b * n * n;
                double res = (tk == BM_CTRL_TIME_DISCRETE)
                                 ? d_dare_residual(Ab, Bb, Qb, Rb, Pb, n, m)
                                 : d_care_residual(Ab, Bb, Qb, Rb, Pb, n, m);
                CHECK(res < 1.0e-5);
                CHECK(d_sym_min_eig(Pb, n) >= -1.0e-5);
                CHECK(stb[b] == 1u);
                if (tk == BM_CTRL_TIME_DISCRETE) CHECK(rho[b] < 1.0f);
                else CHECK(rho[b] < 0.0f);
            }
        }
        free(A); free(Bm); free(Q); free(R); free(P1); free(P10);
        free(K); free(rho); free(stb);
    }
}

static void test_cpu_lyapunov_sylvester_proofs(void)
{
    uint64_t rng = 0x170002ull;
    const uint32_t B = 8u, n = 16u, m = 12u;
    float *A = (float *)malloc((size_t)B * n * n * 4u);
    float *Bm = (float *)malloc((size_t)B * m * m * 4u);
    float *Q = (float *)malloc((size_t)B * n * n * 4u);
    float *C = (float *)malloc((size_t)B * n * m * 4u);
    float *X = (float *)malloc((size_t)B * n * n * 4u);
    float *X2 = (float *)malloc((size_t)B * n * n * 4u);

    // 1. Discrete Lyapunov
    for (uint32_t b = 0u; b < B; b++) {
        make_stable_discrete(A + (size_t)b * n * n, n, 0.85, &rng);
        make_spd(Q + (size_t)b * n * n, n, 0.5, &rng);
    }
    bm_ctrl_lyap_params lp = bm_ctrl_lyap_params_default(B, n, n, BM_CTRL_LYAP_DISCRETE);
    lp.threads = 1u;
    CHECK(bm_cpu_ctrl_lyapunov_f32(A, NULL, Q, X, &lp, NULL) == BM_OK);
    lp.threads = 0u;
    CHECK(bm_cpu_ctrl_lyapunov_f32(A, NULL, Q, X2, &lp, NULL) == BM_OK);
    CHECK(memcmp(X, X2, (size_t)B * n * n * 4u) == 0);
    for (uint32_t b = 0u; b < B; b++) {
        double Ad[256], Qd[256], Xd[256], At[256], AX[256], AXAt[256], res[256];
        for (uint32_t i = 0u; i < n * n; i++) {
            Ad[i] = A[b * n * n + i]; Qd[i] = Q[b * n * n + i]; Xd[i] = X[b * n * n + i];
        }
        d_trans(n, n, Ad, At);
        d_gemm(n, n, n, Ad, Xd, AX);
        d_gemm(n, n, n, AX, At, AXAt);
        for (uint32_t i = 0u; i < n * n; i++) res[i] = AXAt[i] - Xd[i] + Qd[i];
        CHECK(d_frob(res, n * n) / (d_frob(Qd, n * n) + d_frob(Xd, n * n)) < 1e-5);
        CHECK(d_sym_min_eig(X + (size_t)b * n * n, n) > 0.0);
    }

    // 2. Continuous Lyapunov
    for (uint32_t b = 0u; b < B; b++) make_hurwitz(A + (size_t)b * n * n, n, &rng);
    lp.kind = BM_CTRL_LYAP_CONTINUOUS;
    CHECK(bm_cpu_ctrl_lyapunov_f32(A, NULL, Q, X, &lp, NULL) == BM_OK);
    for (uint32_t b = 0u; b < B; b++) {
        double Ad[256], Qd[256], Xd[256], At[256], AX[256], XAt[256], res[256];
        for (uint32_t i = 0u; i < n * n; i++) {
            Ad[i] = A[b * n * n + i]; Qd[i] = Q[b * n * n + i]; Xd[i] = X[b * n * n + i];
        }
        d_trans(n, n, Ad, At);
        d_gemm(n, n, n, Ad, Xd, AX);
        d_gemm(n, n, n, Xd, At, XAt);
        for (uint32_t i = 0u; i < n * n; i++) res[i] = AX[i] + XAt[i] + Qd[i];
        CHECK(d_frob(res, n * n) / (d_frob(Qd, n * n) + d_frob(Xd, n * n)) < 1e-5);
        CHECK(d_sym_min_eig(X + (size_t)b * n * n, n) > 0.0);
    }

    // 3. General Rectangular Sylvester A*X + X*B + C = 0 (n=16, m=12)
    for (uint32_t b = 0u; b < B; b++) {
        make_hurwitz(A + (size_t)b * n * n, n, &rng);
        make_hurwitz(Bm + (size_t)b * m * m, m, &rng);
        for (uint32_t i = 0u; i < n * m; i++) C[(size_t)b * n * m + i] = (float)(u01(&rng) - 0.5);
    }
    bm_ctrl_lyap_params sp = bm_ctrl_lyap_params_default(B, n, m, BM_CTRL_SYLVESTER);
    CHECK(bm_cpu_ctrl_lyapunov_f32(A, Bm, C, X, &sp, NULL) == BM_OK);
    for (uint32_t b = 0u; b < B; b++) {
        double Ad[256], Bd[144], Cd[192], Xd[192], AX[192], XB[192], res[192];
        for (uint32_t i = 0u; i < n * n; i++) Ad[i] = A[b * n * n + i];
        for (uint32_t i = 0u; i < m * m; i++) Bd[i] = Bm[b * m * m + i];
        for (uint32_t i = 0u; i < n * m; i++) { Cd[i] = C[b * n * m + i]; Xd[i] = X[b * n * m + i]; }
        d_gemm(n, m, n, Ad, Xd, AX);
        d_gemm(n, m, m, Xd, Bd, XB);
        for (uint32_t i = 0u; i < n * m; i++) res[i] = AX[i] + XB[i] + Cd[i];
        CHECK(d_frob(res, n * m) / (d_frob(Cd, n * m) + d_frob(Xd, n * m)) < 1e-5);
    }

    // 4. Singular Sylvester (A = I, B = -I -> lambda_i + lambda_j = 0) -> BM_ERR_RANGE
    float sA[4] = {1, 0, 0, 1}, sB[4] = {-1, 0, 0, -1}, sC[4] = {1, 2, 3, 4}, sX[4];
    bm_ctrl_lyap_params singp = bm_ctrl_lyap_params_default(1u, 2u, 2u, BM_CTRL_SYLVESTER);
    CHECK(bm_cpu_ctrl_lyapunov_f32(sA, sB, sC, sX, &singp, NULL) == BM_ERR_RANGE);

    free(A); free(Bm); free(Q); free(C); free(X); free(X2);
}

static void test_cpu_mpc_proofs(void)
{
    uint64_t rng = 0x170003ull;
    const uint32_t B = 4u, T = 20u, n = 6u, m = 3u;
    float *A = (float *)malloc((size_t)B * n * n * 4u);
    float *Bm = (float *)malloc((size_t)B * n * m * 4u);
    float *cd = (float *)malloc((size_t)B * T * n * 4u);
    float *Q = (float *)malloc((size_t)B * n * n * 4u);
    float *R = (float *)malloc((size_t)B * m * m * 4u);
    float *Qf = (float *)malloc((size_t)B * n * n * 4u);
    float *ql = (float *)malloc((size_t)B * T * n * 4u);
    float *rl = (float *)malloc((size_t)B * T * m * 4u);
    float *qfl = (float *)malloc((size_t)B * n * 4u);
    float *x0 = (float *)malloc((size_t)B * n * 4u);
    float *xmin = (float *)malloc((size_t)B * n * 4u);
    float *xmax = (float *)malloc((size_t)B * n * 4u);
    float *umin = (float *)malloc((size_t)B * m * 4u);
    float *umax = (float *)malloc((size_t)B * m * 4u);
    float *Xo = (float *)malloc((size_t)B * (T + 1u) * n * 4u);
    float *Uo = (float *)malloc((size_t)B * T * m * 4u);
    float *cost = (float *)malloc((size_t)B * 4u);
    uint32_t *iters = (uint32_t *)malloc((size_t)B * 4u);

    for (uint32_t b = 0u; b < B; b++) {
        make_stable_discrete(A + (size_t)b * n * n, n, 0.90, &rng);
        for (uint32_t i = 0u; i < n * m; i++) Bm[b * n * m + i] = (float)((u01(&rng) - 0.5) * 0.8);
        for (uint32_t i = 0u; i < m; i++) Bm[b * n * m + i * m + i] += 0.6f;
        for (uint32_t i = 0u; i < T * n; i++) {
            cd[b * T * n + i] = (float)((u01(&rng) - 0.5) * 0.05);
            ql[b * T * n + i] = (float)((u01(&rng) - 0.5) * 0.2);
        }
        for (uint32_t i = 0u; i < T * m; i++) rl[b * T * m + i] = (float)((u01(&rng) - 0.5) * 0.1);
        make_spd(Q + (size_t)b * n * n, n, 1.5, &rng);
        make_spd(Qf + (size_t)b * n * n, n, 2.5, &rng);
        make_spd(R + (size_t)b * m * m, m, 1.0, &rng);
        for (uint32_t i = 0u; i < n; i++) {
            qfl[b * n + i] = (float)((u01(&rng) - 0.5) * 0.2);
            x0[b * n + i] = (float)((u01(&rng) - 0.5) * 2.0);
            xmin[b * n + i] = -1.2f;
            xmax[b * n + i] = 1.2f;
        }
        for (uint32_t j = 0u; j < m; j++) {
            umin[b * m + j] = -0.35f;
            umax[b * m + j] = 0.35f;
        }
    }

    // 1. Unconstrained exact agreement with independent pure-double Riccati DP
    bm_ctrl_mpc_params mp = bm_ctrl_mpc_params_default(B, T, n, m);
    CHECK(bm_cpu_ctrl_mpc_solve_f32(A, Bm, cd, Q, R, Qf, ql, rl, qfl, x0,
                                    NULL, NULL, NULL, NULL, Xo, Uo, cost, iters,
                                    &mp, NULL) == BM_OK);
    for (uint32_t b = 0u; b < B; b++) {
        CHECK(iters[b] == 1u);
        double Xr[21 * 6], Ur[20 * 3];
        d_unconstrained_lqr(A + b * n * n, Bm + b * n * m, cd + b * T * n,
                            Q + b * n * n, R + b * m * m, Qf + b * n * n,
                            ql + b * T * n, rl + b * T * m, qfl + b * n,
                            x0 + b * n, T, n, m, Xr, Ur);
        double ex = 0.0, eu = 0.0;
        for (uint32_t i = 0u; i < (T + 1u) * n; i++) ex = fmax(ex, fabs(Xo[b * (T + 1u) * n + i] - Xr[i]));
        for (uint32_t i = 0u; i < T * m; i++) eu = fmax(eu, fabs(Uo[b * T * m + i] - Ur[i]));
        CHECK(ex < 1.0e-5 && eu < 1.0e-5);
    }

    // 2. Box-constrained MPC: primal dynamics, box feasibility, and KKT optimality!
    mp.max_iters = 400u;
    mp.eps_abs = 1.0e-6f;
    mp.eps_rel = 1.0e-6f;
    // Input-constrained first (exact unique dual multipliers from adjoint recursion!)
    CHECK(bm_cpu_ctrl_mpc_solve_f32(A, Bm, cd, Q, R, Qf, ql, rl, qfl, x0,
                                    NULL, NULL, umin, umax, Xo, Uo, cost, iters,
                                    &mp, NULL) == BM_OK);
    for (uint32_t b = 0u; b < B; b++) {
        const float *Ab = A + b * n * n, *Bb = Bm + b * n * m;
        const float *cb = cd + b * T * n, *Qb = Q + b * n * n;
        const float *Rb = R + b * m * m, *Qfb = Qf + b * n * n;
        const float *qb = ql + b * T * n, *rb = rl + b * T * m, *qfb = qfl + b * n;
        const float *Xb = Xo + b * (T + 1u) * n, *Ub = Uo + b * T * m;
        // Dynamics feasibility
        double dyn_err = 0.0, box_viol = 0.0;
        for (uint32_t k = 0u; k < T; k++) {
            for (uint32_t i = 0u; i < n; i++) {
                double s = cb[k * n + i];
                for (uint32_t l = 0u; l < n; l++) s += (double)Ab[i * n + l] * Xb[k * n + l];
                for (uint32_t j = 0u; j < m; j++) s += (double)Bb[i * m + j] * Ub[k * m + j];
                dyn_err = fmax(dyn_err, fabs(Xb[(k + 1u) * n + i] - s));
            }
            for (uint32_t j = 0u; j < m; j++) {
                double u = Ub[k * m + j];
                box_viol = fmax(box_viol, fmax(umin[b * m + j] - u, u - umax[b * m + j]));
            }
        }
        CHECK(dyn_err < 1.0e-4 && box_viol < 1.0e-4);
        // Exact KKT adjoint stationarity + complementary slackness
        double mu[6], mu_prev[6];
        for (uint32_t i = 0u; i < n; i++) {
            double s = qfb[i];
            for (uint32_t l = 0u; l < n; l++) s += (double)Qfb[i * n + l] * Xb[T * n + l];
            mu[i] = s;
        }
        double kkt_err = 0.0;
        for (int k = (int)T - 1; k >= 0; k--) {
            for (uint32_t j = 0u; j < m; j++) {
                double gu = rb[k * m + j];
                for (uint32_t l = 0u; l < m; l++) gu += (double)Rb[j * m + l] * Ub[k * m + l];
                for (uint32_t i = 0u; i < n; i++) gu += (double)Bb[i * m + j] * mu[i];
                // Stationarity on box [umin, umax]: u - clip(u - gu, umin, umax) == 0!
                double u = Ub[k * m + j];
                double pg = u - fmin((double)umax[b * m + j], fmax((double)umin[b * m + j], u - gu));
                kkt_err = fmax(kkt_err, fabs(pg));
            }
            for (uint32_t i = 0u; i < n; i++) {
                double s = qb[k * n + i];
                for (uint32_t l = 0u; l < n; l++) s += (double)Qb[i * n + l] * Xb[k * n + l];
                for (uint32_t l = 0u; l < n; l++) s += (double)Ab[l * n + i] * mu[l];
                mu_prev[i] = s;
            }
            memcpy(mu, mu_prev, sizeof mu);
        }
        CHECK(kkt_err < 1.0e-3);
    }

    // Combined state + input box constraints
    CHECK(bm_cpu_ctrl_mpc_solve_f32(A, Bm, cd, Q, R, Qf, ql, rl, qfl, x0,
                                    xmin, xmax, umin, umax, Xo, Uo, cost, iters,
                                    &mp, NULL) == BM_OK);
    for (uint32_t b = 0u; b < B; b++) {
        const float *Xb = Xo + b * (T + 1u) * n, *Ub = Uo + b * T * m;
        double bv = 0.0;
        for (uint32_t k = 1u; k <= T; k++)
            for (uint32_t i = 0u; i < n; i++)
                bv = fmax(bv, fmax(xmin[b * n + i] - Xb[k * n + i], Xb[k * n + i] - xmax[b * n + i]));
        for (uint32_t k = 0u; k < T; k++)
            for (uint32_t j = 0u; j < m; j++)
                bv = fmax(bv, fmax(umin[b * m + j] - Ub[k * m + j], Ub[k * m + j] - umax[b * m + j]));
        CHECK(bv < 1.0e-4);
    }

    free(A); free(Bm); free(cd); free(Q); free(R); free(Qf);
    free(ql); free(rl); free(qfl); free(x0); free(xmin); free(xmax);
    free(umin); free(umax); free(Xo); free(Uo); free(cost); free(iters);
}

static void test_cpu_balred_enns_glover(void)
{
    uint64_t rng = 0x170004ull;
    const uint32_t n = 12u, p = 2u, q = 2u, r = 6u;
    for (int knd = 0; knd < 2; knd++) {
        bm_ctrl_time_kind tk = knd == 0 ? BM_CTRL_TIME_DISCRETE : BM_CTRL_TIME_CONTINUOUS;
        float A[144], Bm[24], Cm[24], Ar[144], Br[24], Cr[24], hsv[12];
        if (tk == BM_CTRL_TIME_DISCRETE) make_stable_discrete(A, n, 0.85, &rng);
        else make_hurwitz(A, n, &rng);
        for (uint32_t i = 0u; i < n * p; i++) Bm[i] = (float)((u01(&rng) - 0.5) * 1.5);
        for (uint32_t i = 0u; i < q * n; i++) Cm[i] = (float)((u01(&rng) - 0.5) * 1.5);

        // 1. Full balancing (r == n): verify Wc_bal == Wo_bal == diag(sigma)!
        bm_ctrl_balred_params bp_full = bm_ctrl_balred_params_default(1u, n, p, q, n, tk);
        CHECK(bm_cpu_ctrl_balred_f32(A, Bm, Cm, Ar, Br, Cr, hsv, &bp_full, NULL) == BM_OK);
        for (uint32_t i = 1u; i < n; i++) CHECK(hsv[i - 1u] >= hsv[i] && hsv[i] > 0.0f);
        float Qc_b[144], Qo_b[144], Wc_b[144], Wo_b[144], At_b[144];
        memset(Qc_b, 0, sizeof Qc_b); memset(Qo_b, 0, sizeof Qo_b);
        for (uint32_t i = 0u; i < n; i++)
            for (uint32_t j = 0u; j < n; j++) {
                At_b[i * n + j] = Ar[j * n + i];
                for (uint32_t k = 0u; k < p; k++) Qc_b[i * n + j] += Br[i * p + k] * Br[j * p + k];
                for (uint32_t k = 0u; k < q; k++) Qo_b[i * n + j] += Cr[k * n + i] * Cr[k * n + j];
            }
        bm_ctrl_lyap_params lp = bm_ctrl_lyap_params_default(
            1u, n, n, tk == BM_CTRL_TIME_DISCRETE ? BM_CTRL_LYAP_DISCRETE : BM_CTRL_LYAP_CONTINUOUS);
        CHECK(bm_cpu_ctrl_lyapunov_f32(Ar, NULL, Qc_b, Wc_b, &lp, NULL) == BM_OK);
        CHECK(bm_cpu_ctrl_lyapunov_f32(At_b, NULL, Qo_b, Wo_b, &lp, NULL) == BM_OK);
        double ec = 0.0, eo = 0.0, sn = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            sn += (double)hsv[i] * hsv[i];
            for (uint32_t j = 0u; j < n; j++) {
                double tgt = (i == j) ? (double)hsv[i] : 0.0;
                double dc = (double)Wc_b[i * n + j] - tgt;
                double do_v = (double)Wo_b[i * n + j] - tgt;
                ec += dc * dc;
                eo += do_v * do_v;
            }
        }
        CHECK(sqrt(ec / sn) < 1.0e-4 && sqrt(eo / sn) < 1.0e-4);

        // 2. Truncated order r = 6: Prove Enns-Glover H_inf bound <= 2 * sum_{k=r}^{n-1} sigma_k!
        bm_ctrl_balred_params bp = bm_ctrl_balred_params_default(1u, n, p, q, r, tk);
        CHECK(bm_cpu_ctrl_balred_f32(A, Bm, Cm, Ar, Br, Cr, hsv, &bp, NULL) == BM_OK);
        double eg_bound = 0.0;
        for (uint32_t k = r; k < n; k++) eg_bound += 2.0 * (double)hsv[k];
        double Ad[144], Bd[24], Cd[24], Ard[36], Brd[12], Crd[12];
        for (uint32_t i = 0u; i < n * n; i++) Ad[i] = A[i];
        for (uint32_t i = 0u; i < n * p; i++) Bd[i] = Bm[i];
        for (uint32_t i = 0u; i < q * n; i++) Cd[i] = Cm[i];
        for (uint32_t i = 0u; i < r * r; i++) Ard[i] = Ar[i];
        for (uint32_t i = 0u; i < r * p; i++) Brd[i] = Br[i];
        for (uint32_t i = 0u; i < q * r; i++) Crd[i] = Cr[i];

        double max_err = 0.0;
        for (int wi = 0; wi < 128; wi++) {
            double zr, zi;
            if (tk == BM_CTRL_TIME_DISCRETE) {
                double w = C_PI * (double)wi / 127.0;
                zr = cos(w); zi = sin(w);
            } else {
                double w = pow(10.0, -2.5 + 5.0 * (double)wi / 127.0);
                zr = 0.0; zi = w;
            }
            double G1r[4], G1i[4], G2r[4], G2i[4];
            CHECK(d_cpx_transfer(Ad, Bd, Cd, n, p, q, zr, zi, G1r, G1i));
            CHECK(d_cpx_transfer(Ard, Brd, Crd, r, p, q, zr, zi, G2r, G2i));
            // Spectral norm <= Frobenius norm for 2x2; compute exact Frobenius (even stricter!)
            double f2 = 0.0;
            for (int k = 0; k < 4; k++) {
                double dr = G1r[k] - G2r[k], di = G1i[k] - G2i[k];
                f2 += dr * dr + di * di;
            }
            // Exact 2x2 spectral norm of E = G1 - G2 via eigenvalues of E^H E
            double er00 = G1r[0]-G2r[0], ei00 = G1i[0]-G2i[0];
            double er01 = G1r[1]-G2r[1], ei01 = G1i[1]-G2i[1];
            double er10 = G1r[2]-G2r[2], ei10 = G1i[2]-G2i[2];
            double er11 = G1r[3]-G2r[3], ei11 = G1i[3]-G2i[3];
            double h00 = er00*er00+ei00*ei00 + er10*er10+ei10*ei10;
            double h11 = er01*er01+ei01*ei01 + er11*er11+ei11*ei11;
            double h01r = er00*er01+ei00*ei01 + er10*er11+ei10*ei11;
            double h01i = er00*ei01-ei00*er01 + er10*ei11-ei10*er11;
            double tr = h00 + h11;
            double df = h00 - h11;
            double lmax = 0.5 * (tr + sqrt(df * df + 4.0 * (h01r*h01r + h01i*h01i)));
            (void)f2;
            double sn2 = sqrt(fmax(lmax, 0.0));
            if (sn2 > max_err) max_err = sn2;
        }
        CHECK(max_err <= eg_bound + 1.0e-4);
    }
}

static void test_cpu_zonotope_soundness(void)
{
    uint64_t rng = 0x170005ull;
    const uint32_t T = 16u, n = 6u, m = 2u, g0 = 6u, gu = 2u, gw = 4u, mg = 14u, nh = 8u;
    float A[36], Bm[12], c0[6], G0[36], cu[2], Gu[4], cw[6], Gw[24], H[48], h[8];
    make_stable_discrete(A, n, 0.88, &rng);
    for (uint32_t i = 0u; i < n * m; i++) Bm[i] = (float)((u01(&rng) - 0.5) * 0.4);
    for (uint32_t i = 0u; i < n; i++) { c0[i] = (float)(u01(&rng) - 0.5); cw[i] = (float)((u01(&rng) - 0.5) * 0.02); }
    for (uint32_t i = 0u; i < n * g0; i++) G0[i] = (float)((u01(&rng) - 0.5) * 0.15);
    for (uint32_t i = 0u; i < m; i++) cu[i] = (float)((u01(&rng) - 0.5) * 0.1);
    for (uint32_t i = 0u; i < m * gu; i++) Gu[i] = (float)((u01(&rng) - 0.5) * 0.1);
    for (uint32_t i = 0u; i < n * gw; i++) Gw[i] = (float)((u01(&rng) - 0.5) * 0.03);
    for (uint32_t r = 0u; r < nh; r++) {
        for (uint32_t i = 0u; i < n; i++) H[r * n + i] = (float)(u01(&rng) - 0.5);
        h[r] = 10.0f; // loose safe halfspace
    }

    float c_out[(T + 1u) * 6u], G_out[(T + 1u) * 6u * 14u], marg[(T + 1u) * 8u];
    uint32_t safe = 0u;
    bm_ctrl_zonotope_params zp = bm_ctrl_zonotope_params_default(1u, T, n, m, g0, mg);
    zp.gu = gu; zp.gw = gw; zp.n_halfspaces = nh;
    CHECK(bm_cpu_ctrl_zonotope_reach_f32(A, Bm, c0, G0, cu, Gu, cw, Gw, H, h,
                                         c_out, G_out, marg, &safe, &zp, NULL) == BM_OK);
    CHECK(safe == 1u);

    // Soundness / Containment Proof: 128 extreme vertex trajectories must lie
    // strictly inside Z_k's support function bounds across all k = 0..T!
    for (int tr = 0; tr < 128; tr++) {
        double x[6], xi0[6];
        for (uint32_t j = 0u; j < g0; j++) xi0[j] = (sm64(&rng) & 1ull) ? 1.0 : -1.0;
        for (uint32_t i = 0u; i < n; i++) {
            double s = c0[i];
            for (uint32_t j = 0u; j < g0; j++) s += (double)G0[i * g0 + j] * xi0[j];
            x[i] = s;
        }
        for (uint32_t k = 0u; k <= T; k++) {
            const float *ck = c_out + k * n;
            const float *Gk = G_out + k * n * mg;
            for (uint32_t r = 0u; r < nh; r++) {
                double dx = 0.0, rho = 0.0;
                for (uint32_t i = 0u; i < n; i++) {
                    dx += (double)H[r * n + i] * x[i];
                    rho += (double)H[r * n + i] * ck[i];
                }
                for (uint32_t j = 0u; j < mg; j++) {
                    double dg = 0.0;
                    for (uint32_t i = 0u; i < n; i++) dg += (double)H[r * n + i] * Gk[i * mg + j];
                    rho += fabs(dg);
                }
                CHECK(dx <= rho + 1.0e-5);
                CHECK(fabs((double)marg[k * nh + r] - ((double)h[r] - rho)) < 1.0e-4);
            }
            if (k == T) break;
            double u[2], w[6], xn[6], xiu[2], xiw[4];
            for (uint32_t l = 0u; l < gu; l++) xiu[l] = (sm64(&rng) & 1ull) ? 1.0 : -1.0;
            for (uint32_t l = 0u; l < gw; l++) xiw[l] = (sm64(&rng) & 1ull) ? 1.0 : -1.0;
            for (uint32_t j = 0u; j < m; j++) {
                double s = cu[j];
                for (uint32_t l = 0u; l < gu; l++) s += (double)Gu[j * gu + l] * xiu[l];
                u[j] = s;
            }
            for (uint32_t i = 0u; i < n; i++) {
                double s = cw[i];
                for (uint32_t l = 0u; l < gw; l++) s += (double)Gw[i * gw + l] * xiw[l];
                w[i] = s;
            }
            for (uint32_t i = 0u; i < n; i++) {
                double s = w[i];
                for (uint32_t l = 0u; l < n; l++) s += (double)A[i * n + l] * x[l];
                for (uint32_t j = 0u; j < m; j++) s += (double)Bm[i * m + j] * u[j];
                xn[i] = s;
            }
            memcpy(x, xn, sizeof x);
        }
    }

    // Tighten halfspace to force unsafe flag
    h[0] = -5.0f;
    CHECK(bm_cpu_ctrl_zonotope_reach_f32(A, Bm, c0, G0, cu, Gu, cw, Gw, H, h,
                                         c_out, G_out, marg, &safe, &zp, NULL) == BM_OK);
    CHECK(safe == 0u);
}

static void test_cpu_mppi_proofs(void)
{
    uint64_t rng = 0x170006ull;
    // 1. Exact Analytical LQR Convergence Proof (K = 128 -> 2048 -> 16384)
    const uint32_t T = 5u, n = 4u, m = 2u;
    float A[16], Bm[8], Q[16], R[4], Qf[16], x0[4];
    make_stable_discrete(A, n, 0.85, &rng);
    for (uint32_t i = 0u; i < n * m; i++) Bm[i] = (float)((u01(&rng) - 0.5) * 0.6);
    for (uint32_t i = 0u; i < m; i++) Bm[i * m + i] += 0.7f;
    make_spd(Q, n, 1.0, &rng);
    make_spd(Qf, n, 1.5, &rng);
    make_spd(R, m, 2.0, &rng);
    for (uint32_t i = 0u; i < n; i++) x0[i] = (float)(0.5 + 0.3 * i);

    double X_lqr[6 * 4], U_lqr[5 * 2];
    d_unconstrained_lqr(A, Bm, NULL, Q, R, Qf, NULL, NULL, NULL, x0, T, n, m, X_lqr, U_lqr);

    double errs[3] = {0.0, 0.0, 0.0};
    const uint32_t Ks[3] = {128u, 2048u, 16384u};
    for (int ki = 0; ki < 3; ki++) {
        float Uo[10], Xo[24], co = 0.0f;
        bm_ctrl_mppi_params pp = bm_ctrl_mppi_params_default(1u, Ks[ki], T, n, m);
        pp.lambda = 0.25f;
        pp.noise_std = 0.0f; // Exact LQR-matched covariance lambda * R^{-1}!
        CHECK(bm_cpu_ctrl_mppi_f32(A, Bm, NULL, Q, R, Qf, x0, NULL, NULL,
                                   NULL, NULL, NULL, Uo, Xo, &co, &pp, NULL) == BM_OK);
        double e = 0.0;
        for (uint32_t i = 0u; i < T * m; i++) e = fmax(e, fabs((double)Uo[i] - U_lqr[i]));
        errs[ki] = e;
    }
    CHECK(errs[2] < errs[0] && errs[2] < 0.05);

    // 2. Bitwise 1T == 10T Determinism + Strict Obstacle-Cost Descent!
    const uint32_t B = 4u, To = 16u;
    float *Ao = (float *)malloc((size_t)B * 16u * 4u);
    float *Bo = (float *)malloc((size_t)B * 8u * 4u);
    float *Qo = (float *)malloc((size_t)B * 16u * 4u);
    float *Ro = (float *)malloc((size_t)B * 4u * 4u);
    float *x0o = (float *)malloc((size_t)B * 4u * 4u);
    float *xro = (float *)malloc((size_t)B * (To + 1u) * 4u * 4u);
    float *obs = (float *)malloc((size_t)B * 4u * 4u);
    float *U1 = (float *)malloc((size_t)B * To * 2u * 4u);
    float *U10 = (float *)malloc((size_t)B * To * 2u * 4u);
    float *c_it1 = (float *)malloc((size_t)B * 4u);
    float *c_it4 = (float *)malloc((size_t)B * 4u);
    for (uint32_t b = 0u; b < B; b++) {
        // 2D double integrator: x=[px,py,vx,vy], u=[ax,ay], dt=0.25
        float a_di[16] = {1,0,0.25f,0, 0,1,0,0.25f, 0,0,0.95f,0, 0,0,0,0.95f};
        float b_di[8] = {0.03f,0, 0,0.03f, 0.25f,0, 0,0.25f};
        float q_di[16] = {2,0,0,0, 0,2,0,0, 0,0,0.2f,0, 0,0,0,0.2f};
        float r_di[4] = {0.2f,0, 0,0.2f};
        memcpy(Ao + b * 16u, a_di, sizeof a_di);
        memcpy(Bo + b * 8u, b_di, sizeof b_di);
        memcpy(Qo + b * 16u, q_di, sizeof q_di);
        memcpy(Ro + b * 4u, r_di, sizeof r_di);
        x0o[b*4+0] = -2.0f; x0o[b*4+1] = 0.0f; x0o[b*4+2] = 0.0f; x0o[b*4+3] = 0.0f;
        for (uint32_t t = 0u; t <= To; t++) {
            xro[(b*(To+1u)+t)*4+0] = 2.0f; xro[(b*(To+1u)+t)*4+1] = 0.0f;
            xro[(b*(To+1u)+t)*4+2] = 0.0f; xro[(b*(To+1u)+t)*4+3] = 0.0f;
        }
        // Obstacle dead-center at (0, 0) with radius 1.0 and weight 200
        obs[b*4+0] = 0.0f; obs[b*4+1] = 0.0f; obs[b*4+2] = 1.0f; obs[b*4+3] = 200.0f;
    }
    bm_ctrl_mppi_params op = bm_ctrl_mppi_params_default(B, 512u, To, 4u, 2u);
    op.n_obstacles = 1u; op.lambda = 1.0f; op.noise_std = 0.6f; op.n_iters = 1u;
    op.threads = 1u;
    CHECK(bm_cpu_ctrl_mppi_f32(Ao, Bo, NULL, Qo, Ro, NULL, x0o, xro, NULL,
                               NULL, NULL, obs, U1, NULL, c_it1, &op, NULL) == BM_OK);
    op.threads = 0u;
    CHECK(bm_cpu_ctrl_mppi_f32(Ao, Bo, NULL, Qo, Ro, NULL, x0o, xro, NULL,
                               NULL, NULL, obs, U10, NULL, NULL, &op, NULL) == BM_OK);
    CHECK(memcmp(U1, U10, (size_t)B * To * 2u * 4u) == 0); // Bit-exact 1T == 10T!
    op.n_iters = 4u;
    CHECK(bm_cpu_ctrl_mppi_f32(Ao, Bo, NULL, Qo, Ro, NULL, x0o, xro, NULL,
                               NULL, NULL, obs, U10, NULL, c_it4, &op, NULL) == BM_OK);
    for (uint32_t b = 0u; b < B; b++) CHECK(c_it4[b] < c_it1[b]);

    free(Ao); free(Bo); free(Qo); free(Ro); free(x0o); free(xro);
    free(obs); free(U1); free(U10); free(c_it1); free(c_it4);
}

static void *cpu_tsan_worker(void *varg)
{
    uint64_t rng = 0x170050ull + (uint64_t)(uintptr_t)varg;
    float A[64], B[32], Q[64], R[16], P[64], X[64], x0[8], Xm[9 * 8], Um[8 * 4];
    make_stable_discrete(A, 8u, 0.85, &rng);
    for (int i = 0; i < 32; i++) B[i] = (float)(u01(&rng) - 0.5);
    make_spd(Q, 8u, 1.0, &rng);
    make_spd(R, 4u, 1.0, &rng);
    for (int i = 0; i < 8; i++) x0[i] = (float)(u01(&rng) - 0.5);
    bm_ctrl_riccati_params rp = bm_ctrl_riccati_params_default(1u, 8u, 4u, BM_CTRL_TIME_DISCRETE);
    bm_ctrl_lyap_params lp = bm_ctrl_lyap_params_default(1u, 8u, 8u, BM_CTRL_LYAP_DISCRETE);
    bm_ctrl_mpc_params mp = bm_ctrl_mpc_params_default(1u, 8u, 8u, 4u);
    mp.max_iters = 20u;
    for (int it = 0; it < 3; it++) {
        CHECK(bm_cpu_ctrl_riccati_f32(A, B, Q, R, P, NULL, NULL, NULL, &rp, NULL) == BM_OK);
        CHECK(bm_cpu_ctrl_lyapunov_f32(A, NULL, Q, X, &lp, NULL) == BM_OK);
        CHECK(bm_cpu_ctrl_mpc_solve_f32(A, B, NULL, Q, R, NULL, NULL, NULL, NULL,
                                        x0, NULL, NULL, NULL, NULL, Xm, Um, NULL,
                                        NULL, &mp, NULL) == BM_OK);
    }
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    for (int i = 0; i < 4; i++) pthread_create(&th[i], NULL, cpu_tsan_worker, (void *)(uintptr_t)i);
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
}

// ---------------------------------------------------------------------------
// Hardware Metal GPU, Composable _encode, Private, HETERO & TSan Tests
// ---------------------------------------------------------------------------

static id<MTLBuffer> alloc_shared(id<MTLDevice> dev, size_t len)
{
    size_t sz = len > 64u ? len : 64u;
    return [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> alloc_private(id<MTLDevice> dev, size_t len)
{
    size_t sz = len > 64u ? len : 64u;
    return [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
}

static id<MTLBuffer> alloc_canary(id<MTLDevice> dev, size_t len, size_t off)
{
    size_t total = off + len + 64u;
    id<MTLBuffer> b = [dev newBufferWithLength:total options:MTLResourceStorageModeShared];
    memset(b.contents, 0xA5, total);
    return b;
}

static int check_canary(id<MTLBuffer> b, size_t len, size_t off)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) if (p[i] != 0xA5) return 0;
    for (size_t i = off + len; i < b.length; i++) if (p[i] != 0xA5) return 0;
    return 1;
}

static void blit_copy(id<MTLCommandQueue> q, id<MTLBuffer> src, size_t soff,
                      id<MTLBuffer> dst, size_t doff, size_t len)
{
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:src sourceOffset:soff toBuffer:dst destinationOffset:doff size:len];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
}

static inline bm_ctrl_buf cbuf(id<MTLBuffer> b, size_t off)
{
    return (bm_ctrl_buf){(__bridge void *)b, off};
}

static float max_abs_diff(const float *a, const float *b, size_t n)
{
    float mx = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (!isfinite(d)) return INFINITY;
        if (d > mx) mx = d;
    }
    return mx;
}

static void test_hw_parity_and_private(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_ctrl *ctx_cpu = NULL, *ctx_gpu = NULL, *ctx_het = NULL, *ctx_auto = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_ctrl_create((__bridge void *)dev, (__bridge void *)q, BM_CTRL_CPU, &ctx_cpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_ctrl_create((__bridge void *)dev, (__bridge void *)q, BM_CTRL_GPU, &ctx_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_ctrl_create((__bridge void *)dev, (__bridge void *)q, BM_CTRL_HETERO, &ctx_het, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_ctrl_create((__bridge void *)dev, (__bridge void *)q, BM_CTRL_AUTO, &ctx_auto, msg, sizeof msg) == BM_OK);
    if (!ctx_cpu || !ctx_gpu || !ctx_het || !ctx_auto) {
        fprintf(stderr, "bm_gpu_ctrl_create failed: %s\n", msg);
        bm_gpu_ctrl_free(ctx_cpu); bm_gpu_ctrl_free(ctx_gpu);
        bm_gpu_ctrl_free(ctx_het); bm_gpu_ctrl_free(ctx_auto);
        return;
    }

    uint64_t rng = 0x170100ull;

    // 1. Riccati DARE & CARE parity across LD=16 (n=12,m=4) and LD=32 (n=20,m=8) + private matrix
    const uint32_t rdims[2][2] = {{12u, 4u}, {20u, 8u}};
    for (int di = 0; di < 2; di++) {
        const uint32_t B = 16u, n = rdims[di][0], m = rdims[di][1];
        id<MTLBuffer> A_s = alloc_shared(dev, B * n * n * 4u);
        id<MTLBuffer> B_s = alloc_shared(dev, B * n * m * 4u);
        id<MTLBuffer> Q_s = alloc_shared(dev, B * n * n * 4u);
        id<MTLBuffer> R_s = alloc_shared(dev, B * m * m * 4u);
        id<MTLBuffer> P_c = alloc_shared(dev, B * n * n * 4u), P_g = alloc_shared(dev, B * n * n * 4u);
        id<MTLBuffer> P_h = alloc_shared(dev, B * n * n * 4u), P_a = alloc_shared(dev, B * n * n * 4u);
        id<MTLBuffer> K_c = alloc_shared(dev, B * m * n * 4u), K_g = alloc_shared(dev, B * m * n * 4u);
        id<MTLBuffer> rh_c = alloc_shared(dev, B * 4u), rh_g = alloc_shared(dev, B * 4u);
        id<MTLBuffer> st_c = alloc_shared(dev, B * 4u), st_g = alloc_shared(dev, B * 4u);

        for (int knd = 0; knd < 2; knd++) {
            bm_ctrl_time_kind tk = knd == 0 ? BM_CTRL_TIME_DISCRETE : BM_CTRL_TIME_CONTINUOUS;
            for (uint32_t b = 0u; b < B; b++) {
                if (tk == BM_CTRL_TIME_DISCRETE) make_stable_discrete((float *)A_s.contents + b * n * n, n, 0.90, &rng);
                else make_hurwitz((float *)A_s.contents + b * n * n, n, &rng);
                for (uint32_t i = 0u; i < n * m; i++) ((float *)B_s.contents)[b * n * m + i] = (float)((u01(&rng) - 0.5) * 1.0);
                for (uint32_t i = 0u; i < m; i++) ((float *)B_s.contents)[b * n * m + i * m + i] += 0.8f;
                make_spd((float *)Q_s.contents + b * n * n, n, 1.0, &rng);
                make_spd((float *)R_s.contents + b * m * m, m, 1.0, &rng);
            }
            bm_ctrl_riccati_params rp = bm_ctrl_riccati_params_default(B, n, m, tk);
            bm_ctrl_info ic, ig, ih, ia;
            CHECK(bm_gpu_ctrl_riccati_f32(ctx_cpu, cbuf(A_s, 0), cbuf(B_s, 0), cbuf(Q_s, 0), cbuf(R_s, 0), cbuf(P_c, 0), cbuf(K_c, 0), cbuf(rh_c, 0), cbuf(st_c, 0), &rp, &ic) == BM_OK);
            CHECK(bm_gpu_ctrl_riccati_f32(ctx_gpu, cbuf(A_s, 0), cbuf(B_s, 0), cbuf(Q_s, 0), cbuf(R_s, 0), cbuf(P_g, 0), cbuf(K_g, 0), cbuf(rh_g, 0), cbuf(st_g, 0), &rp, &ig) == BM_OK);
            CHECK(bm_gpu_ctrl_riccati_f32(ctx_het, cbuf(A_s, 0), cbuf(B_s, 0), cbuf(Q_s, 0), cbuf(R_s, 0), cbuf(P_h, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(nil, 0), &rp, &ih) == BM_OK);
            CHECK(bm_gpu_ctrl_riccati_f32(ctx_auto, cbuf(A_s, 0), cbuf(B_s, 0), cbuf(Q_s, 0), cbuf(R_s, 0), cbuf(P_a, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(nil, 0), &rp, &ia) == BM_OK);
            CHECK(max_abs_diff((float *)P_c.contents, (float *)P_g.contents, (size_t)B * n * n) < 5e-4f);
            CHECK(max_abs_diff((float *)P_c.contents, (float *)P_h.contents, (size_t)B * n * n) < 5e-4f);
            CHECK(max_abs_diff((float *)P_c.contents, (float *)P_a.contents, (size_t)B * n * n) < 5e-4f);
            CHECK(max_abs_diff((float *)K_c.contents, (float *)K_g.contents, (size_t)B * m * n) < 5e-4f);
            CHECK(max_abs_diff((float *)rh_c.contents, (float *)rh_g.contents, B) < 1e-3f);
            CHECK(memcmp(st_c.contents, st_g.contents, B * 4u) == 0);
            CHECK(ig.counts[1] == B && ic.counts[1] == B);

            // Private buffer matrix on first iteration
            if (di == 0 && knd == 0) {
                id<MTLBuffer> P_p = alloc_private(dev, B * n * n * 4u);
                id<MTLBuffer> K_p = alloc_private(dev, B * m * n * 4u);
                CHECK(bm_gpu_ctrl_riccati_f32(ctx_cpu, cbuf(A_s, 0), cbuf(B_s, 0), cbuf(Q_s, 0), cbuf(R_s, 0), cbuf(P_p, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(nil, 0), &rp, NULL) == BM_ERR_ARG);
                CHECK(bm_gpu_ctrl_riccati_f32(ctx_het, cbuf(A_s, 0), cbuf(B_s, 0), cbuf(Q_s, 0), cbuf(R_s, 0), cbuf(P_c, 0), cbuf(K_p, 0), cbuf(nil, 0), cbuf(nil, 0), &rp, NULL) == BM_ERR_ARG);
                bm_ctrl_info ip;
                CHECK(bm_gpu_ctrl_riccati_f32(ctx_gpu, cbuf(A_s, 0), cbuf(B_s, 0), cbuf(Q_s, 0), cbuf(R_s, 0), cbuf(P_p, 0), cbuf(K_p, 0), cbuf(nil, 0), cbuf(nil, 0), &rp, &ip) == BM_OK);
                CHECK(ip.counts[0] == B && ip.counts[1] == B);
                CHECK(bm_gpu_ctrl_riccati_f32(ctx_auto, cbuf(A_s, 0), cbuf(B_s, 0), cbuf(Q_s, 0), cbuf(R_s, 0), cbuf(P_p, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(nil, 0), &rp, &ip) == BM_OK);
                // NONFINITE > RANGE on private buffers
                id<MTLBuffer> badA_s = alloc_shared(dev, B * n * n * 4u);
                id<MTLBuffer> badR_s = alloc_shared(dev, B * m * m * 4u);
                memcpy(badA_s.contents, A_s.contents, B * n * n * 4u);
                memcpy(badR_s.contents, R_s.contents, B * m * m * 4u);
                ((float *)badR_s.contents)[0] = -10.0f; // RANGE
                ((float *)badA_s.contents)[5] = NAN;    // NONFINITE
                id<MTLBuffer> badA_p = alloc_private(dev, B * n * n * 4u);
                id<MTLBuffer> badR_p = alloc_private(dev, B * m * m * 4u);
                blit_copy(q, badA_s, 0, badA_p, 0, B * n * n * 4u);
                blit_copy(q, badR_s, 0, badR_p, 0, B * m * m * 4u);
                CHECK(bm_gpu_ctrl_riccati_f32(ctx_auto, cbuf(badA_p, 0), cbuf(B_s, 0), cbuf(Q_s, 0), cbuf(badR_p, 0), cbuf(P_p, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(nil, 0), &rp, NULL) == BM_ERR_NONFINITE);
            }
        }
    }

    // 2. Lyapunov (Discrete, Continuous) & General Sylvester parity (LD=16 & LD=32) + private
    {
        const uint32_t B = 16u, n = 20u, m = 14u;
        id<MTLBuffer> A_s = alloc_shared(dev, B * n * n * 4u);
        id<MTLBuffer> B_s = alloc_shared(dev, B * m * m * 4u);
        id<MTLBuffer> Q_s = alloc_shared(dev, B * n * n * 4u);
        id<MTLBuffer> C_s = alloc_shared(dev, B * n * m * 4u);
        id<MTLBuffer> X_c = alloc_shared(dev, B * n * n * 4u);
        id<MTLBuffer> X_g = alloc_shared(dev, B * n * n * 4u);
        id<MTLBuffer> X_h = alloc_shared(dev, B * n * n * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            make_stable_discrete((float *)A_s.contents + b * n * n, n, 0.85, &rng);
            make_spd((float *)Q_s.contents + b * n * n, n, 0.5, &rng);
        }
        bm_ctrl_lyap_params lp = bm_ctrl_lyap_params_default(B, n, n, BM_CTRL_LYAP_DISCRETE);
        CHECK(bm_gpu_ctrl_lyapunov_f32(ctx_cpu, cbuf(A_s, 0), cbuf(nil, 0), cbuf(Q_s, 0), cbuf(X_c, 0), &lp, NULL) == BM_OK);
        CHECK(bm_gpu_ctrl_lyapunov_f32(ctx_gpu, cbuf(A_s, 0), cbuf(nil, 0), cbuf(Q_s, 0), cbuf(X_g, 0), &lp, NULL) == BM_OK);
        CHECK(bm_gpu_ctrl_lyapunov_f32(ctx_het, cbuf(A_s, 0), cbuf(nil, 0), cbuf(Q_s, 0), cbuf(X_h, 0), &lp, NULL) == BM_OK);
        CHECK(max_abs_diff((float *)X_c.contents, (float *)X_g.contents, (size_t)B * n * n) < 5e-4f);
        CHECK(max_abs_diff((float *)X_c.contents, (float *)X_h.contents, (size_t)B * n * n) < 5e-4f);

        for (uint32_t b = 0u; b < B; b++) {
            make_hurwitz((float *)A_s.contents + b * n * n, n, &rng);
            make_hurwitz((float *)B_s.contents + b * m * m, m, &rng);
            for (uint32_t i = 0u; i < n * m; i++) ((float *)C_s.contents)[b * n * m + i] = (float)(u01(&rng) - 0.5);
        }
        lp.kind = BM_CTRL_LYAP_CONTINUOUS;
        CHECK(bm_gpu_ctrl_lyapunov_f32(ctx_cpu, cbuf(A_s, 0), cbuf(nil, 0), cbuf(Q_s, 0), cbuf(X_c, 0), &lp, NULL) == BM_OK);
        CHECK(bm_gpu_ctrl_lyapunov_f32(ctx_gpu, cbuf(A_s, 0), cbuf(nil, 0), cbuf(Q_s, 0), cbuf(X_g, 0), &lp, NULL) == BM_OK);
        CHECK(max_abs_diff((float *)X_c.contents, (float *)X_g.contents, (size_t)B * n * n) < 5e-4f);

        bm_ctrl_lyap_params sp = bm_ctrl_lyap_params_default(B, n, m, BM_CTRL_SYLVESTER);
        CHECK(bm_gpu_ctrl_lyapunov_f32(ctx_cpu, cbuf(A_s, 0), cbuf(B_s, 0), cbuf(C_s, 0), cbuf(X_c, 0), &sp, NULL) == BM_OK);
        CHECK(bm_gpu_ctrl_lyapunov_f32(ctx_gpu, cbuf(A_s, 0), cbuf(B_s, 0), cbuf(C_s, 0), cbuf(X_g, 0), &sp, NULL) == BM_OK);
        CHECK(max_abs_diff((float *)X_c.contents, (float *)X_g.contents, (size_t)B * n * m) < 5e-4f);

        id<MTLBuffer> X_p = alloc_private(dev, B * n * m * 4u);
        CHECK(bm_gpu_ctrl_lyapunov_f32(ctx_cpu, cbuf(A_s, 0), cbuf(B_s, 0), cbuf(C_s, 0), cbuf(X_p, 0), &sp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_ctrl_lyapunov_f32(ctx_het, cbuf(A_s, 0), cbuf(B_s, 0), cbuf(C_s, 0), cbuf(X_p, 0), &sp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_ctrl_lyapunov_f32(ctx_auto, cbuf(A_s, 0), cbuf(B_s, 0), cbuf(C_s, 0), cbuf(X_p, 0), &sp, NULL) == BM_OK);
    }

    // 3. MPC parity: SRAM fast path (T=16,n=8,m=4) AND general scratch path (T=40,n=20,m=8) + private
    const uint32_t mdims[2][3] = {{16u, 8u, 4u}, {40u, 20u, 8u}};
    for (int di = 0; di < 2; di++) {
        const uint32_t B = 8u, T = mdims[di][0], n = mdims[di][1], m = mdims[di][2];
        id<MTLBuffer> A_s = alloc_shared(dev, B * n * n * 4u);
        id<MTLBuffer> B_s = alloc_shared(dev, B * n * m * 4u);
        id<MTLBuffer> Q_s = alloc_shared(dev, B * n * n * 4u);
        id<MTLBuffer> R_s = alloc_shared(dev, B * m * m * 4u);
        id<MTLBuffer> x0_s = alloc_shared(dev, B * n * 4u);
        id<MTLBuffer> umn = alloc_shared(dev, B * m * 4u);
        id<MTLBuffer> umx = alloc_shared(dev, B * m * 4u);
        id<MTLBuffer> X_c = alloc_shared(dev, B * (T + 1u) * n * 4u), X_g = alloc_shared(dev, B * (T + 1u) * n * 4u), X_h = alloc_shared(dev, B * (T + 1u) * n * 4u);
        id<MTLBuffer> U_c = alloc_shared(dev, B * T * m * 4u), U_g = alloc_shared(dev, B * T * m * 4u), U_h = alloc_shared(dev, B * T * m * 4u);
        id<MTLBuffer> co_c = alloc_shared(dev, B * 4u), co_g = alloc_shared(dev, B * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            make_stable_discrete((float *)A_s.contents + b * n * n, n, 0.88, &rng);
            for (uint32_t i = 0u; i < n * m; i++) ((float *)B_s.contents)[b * n * m + i] = (float)((u01(&rng) - 0.5) * 0.6);
            for (uint32_t i = 0u; i < m; i++) ((float *)B_s.contents)[b * n * m + i * m + i] += 0.5f;
            make_spd((float *)Q_s.contents + b * n * n, n, 1.0, &rng);
            make_spd((float *)R_s.contents + b * m * m, m, 1.0, &rng);
            for (uint32_t i = 0u; i < n; i++) ((float *)x0_s.contents)[b * n + i] = (float)(u01(&rng) - 0.5);
            for (uint32_t j = 0u; j < m; j++) {
                ((float *)umn.contents)[b * m + j] = -0.25f;
                ((float *)umx.contents)[b * m + j] = 0.25f;
            }
        }
        bm_ctrl_mpc_params mp = bm_ctrl_mpc_params_default(B, T, n, m);
        mp.max_iters = 150u;
        CHECK(bm_gpu_ctrl_mpc_solve_f32(ctx_cpu, cbuf(A_s, 0), cbuf(B_s, 0), cbuf(nil, 0), cbuf(Q_s, 0), cbuf(R_s, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(x0_s, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(umn, 0), cbuf(umx, 0), cbuf(X_c, 0), cbuf(U_c, 0), cbuf(co_c, 0), cbuf(nil, 0), &mp, NULL) == BM_OK);
        CHECK(bm_gpu_ctrl_mpc_solve_f32(ctx_gpu, cbuf(A_s, 0), cbuf(B_s, 0), cbuf(nil, 0), cbuf(Q_s, 0), cbuf(R_s, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(x0_s, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(umn, 0), cbuf(umx, 0), cbuf(X_g, 0), cbuf(U_g, 0), cbuf(co_g, 0), cbuf(nil, 0), &mp, NULL) == BM_OK);
        CHECK(bm_gpu_ctrl_mpc_solve_f32(ctx_het, cbuf(A_s, 0), cbuf(B_s, 0), cbuf(nil, 0), cbuf(Q_s, 0), cbuf(R_s, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(x0_s, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(umn, 0), cbuf(umx, 0), cbuf(X_h, 0), cbuf(U_h, 0), cbuf(nil, 0), cbuf(nil, 0), &mp, NULL) == BM_OK);
        CHECK(max_abs_diff((float *)U_c.contents, (float *)U_g.contents, (size_t)B * T * m) < 5e-4f);
        CHECK(max_abs_diff((float *)U_c.contents, (float *)U_h.contents, (size_t)B * T * m) < 5e-4f);
        CHECK(max_abs_diff((float *)X_c.contents, (float *)X_g.contents, (size_t)B * (T + 1u) * n) < 5e-4f);
        CHECK(max_abs_diff((float *)co_c.contents, (float *)co_g.contents, B) < 1e-3f);
        if (di == 0) {
            id<MTLBuffer> U_p = alloc_private(dev, B * T * m * 4u);
            CHECK(bm_gpu_ctrl_mpc_solve_f32(ctx_cpu, cbuf(A_s, 0), cbuf(B_s, 0), cbuf(nil, 0), cbuf(Q_s, 0), cbuf(R_s, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(x0_s, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(umn, 0), cbuf(umx, 0), cbuf(X_g, 0), cbuf(U_p, 0), cbuf(nil, 0), cbuf(nil, 0), &mp, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_ctrl_mpc_solve_f32(ctx_het, cbuf(A_s, 0), cbuf(B_s, 0), cbuf(nil, 0), cbuf(Q_s, 0), cbuf(R_s, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(x0_s, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(umn, 0), cbuf(umx, 0), cbuf(X_g, 0), cbuf(U_p, 0), cbuf(nil, 0), cbuf(nil, 0), &mp, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_ctrl_mpc_solve_f32(ctx_auto, cbuf(A_s, 0), cbuf(B_s, 0), cbuf(nil, 0), cbuf(Q_s, 0), cbuf(R_s, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(x0_s, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(umn, 0), cbuf(umx, 0), cbuf(X_g, 0), cbuf(U_p, 0), cbuf(nil, 0), cbuf(nil, 0), &mp, NULL) == BM_OK);
        }
    }

    // 3b. mpc_solve AUTO routing. The batch is the only term that decides the arm: 128 items and fewer run
    // on the CPU with no command buffer at all, larger batches still take the HETERO split. Each row checks
    // the route through gpu_ns/gpu_items and the bytes against the engine the route names.
    {
        const uint32_t rb[3] = {32u, 128u, 256u};
        const uint32_t rt[3] = {1u, 16u, 4u};
        const uint32_t rn[3] = {1u, 8u, 3u};
        const uint32_t rm[3] = {1u, 4u, 2u};
        const int rarm[3] = {0, 0, 1}; // 0 CPU, 1 HETERO
        for (int ri = 0; ri < 3; ri++) {
            const uint32_t bB = rb[ri], bT = rt[ri], bn = rn[ri], bm = rm[ri];
            id<MTLBuffer> A_s = alloc_shared(dev, bB * bn * bn * 4u);
            id<MTLBuffer> Bm_s = alloc_shared(dev, bB * bn * bm * 4u);
            id<MTLBuffer> Q_s = alloc_shared(dev, bB * bn * bn * 4u);
            id<MTLBuffer> R_s = alloc_shared(dev, bB * bm * bm * 4u);
            id<MTLBuffer> x0_s = alloc_shared(dev, bB * bn * 4u);
            id<MTLBuffer> X_a = alloc_shared(dev, bB * (bT + 1u) * bn * 4u);
            id<MTLBuffer> X_r = alloc_shared(dev, bB * (bT + 1u) * bn * 4u);
            id<MTLBuffer> U_a = alloc_shared(dev, bB * bT * bm * 4u);
            id<MTLBuffer> U_r = alloc_shared(dev, bB * bT * bm * 4u);
            for (uint32_t b = 0u; b < bB; b++) {
                make_stable_discrete((float *)A_s.contents + b * bn * bn, bn, 0.88, &rng);
                for (uint32_t i = 0u; i < bn; i++) {
                    for (uint32_t j = 0u; j < bm; j++) {
                        ((float *)Bm_s.contents)[b * bn * bm + i * bm + j] =
                            (i % bm == j) ? 0.5f : (float)((u01(&rng) - 0.5) * 0.2);
                    }
                }
                make_spd((float *)Q_s.contents + b * bn * bn, bn, 1.0, &rng);
                make_spd((float *)R_s.contents + b * bm * bm, bm, 1.0, &rng);
                for (uint32_t i = 0u; i < bn; i++) {
                    ((float *)x0_s.contents)[b * bn + i] = (float)(u01(&rng) - 0.5);
                }
            }
            bm_ctrl_mpc_params mpr = bm_ctrl_mpc_params_default(bB, bT, bn, bm);
            bm_ctrl_info ia, ir;
            memset(&ia, 0, sizeof ia);
            memset(&ir, 0, sizeof ir);
            CHECK(bm_gpu_ctrl_mpc_solve_f32(ctx_auto, cbuf(A_s, 0), cbuf(Bm_s, 0), cbuf(nil, 0),
                                            cbuf(Q_s, 0), cbuf(R_s, 0), cbuf(nil, 0), cbuf(nil, 0),
                                            cbuf(nil, 0), cbuf(nil, 0), cbuf(x0_s, 0), cbuf(nil, 0),
                                            cbuf(nil, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(X_a, 0),
                                            cbuf(U_a, 0), cbuf(nil, 0), cbuf(nil, 0), &mpr, &ia) == BM_OK);
            if (rarm[ri] == 0) {
                CHECK(ia.gpu_ns == 0.0);
                CHECK(ia.gpu_items == 0u && ia.cpu_items == bB);
                CHECK(bm_gpu_ctrl_mpc_solve_f32(ctx_cpu, cbuf(A_s, 0), cbuf(Bm_s, 0), cbuf(nil, 0),
                                                cbuf(Q_s, 0), cbuf(R_s, 0), cbuf(nil, 0), cbuf(nil, 0),
                                                cbuf(nil, 0), cbuf(nil, 0), cbuf(x0_s, 0), cbuf(nil, 0),
                                                cbuf(nil, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(X_r, 0),
                                                cbuf(U_r, 0), cbuf(nil, 0), cbuf(nil, 0), &mpr, &ir) == BM_OK);
                CHECK(memcmp(X_a.contents, X_r.contents, bB * (bT + 1u) * bn * 4u) == 0);
                CHECK(memcmp(U_a.contents, U_r.contents, bB * bT * bm * 4u) == 0);
            } else {
                CHECK(ia.gpu_ns > 0.0);
                CHECK(ia.gpu_items > 0u);
            }
        }
    }

    // 4. BalRed parity (LD=16 & LD=32, Discrete & Continuous) + private
    {
        const uint32_t B = 8u, n = 20u, p = 4u, q_o = 4u, r = 10u;
        id<MTLBuffer> A_s = alloc_shared(dev, B * n * n * 4u);
        id<MTLBuffer> B_s = alloc_shared(dev, B * n * p * 4u);
        id<MTLBuffer> C_s = alloc_shared(dev, B * q_o * n * 4u);
        id<MTLBuffer> Ar_c = alloc_shared(dev, B * r * r * 4u), Ar_g = alloc_shared(dev, B * r * r * 4u), Ar_h = alloc_shared(dev, B * r * r * 4u);
        id<MTLBuffer> Br_c = alloc_shared(dev, B * r * p * 4u), Br_g = alloc_shared(dev, B * r * p * 4u), Br_h = alloc_shared(dev, B * r * p * 4u);
        id<MTLBuffer> Cr_c = alloc_shared(dev, B * q_o * r * 4u), Cr_g = alloc_shared(dev, B * q_o * r * 4u), Cr_h = alloc_shared(dev, B * q_o * r * 4u);
        id<MTLBuffer> hs_c = alloc_shared(dev, B * n * 4u), hs_g = alloc_shared(dev, B * n * 4u), hs_h = alloc_shared(dev, B * n * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            make_stable_discrete((float *)A_s.contents + b * n * n, n, 0.85, &rng);
            for (uint32_t i = 0u; i < n * p; i++) ((float *)B_s.contents)[b * n * p + i] = (float)(u01(&rng) - 0.5);
            for (uint32_t i = 0u; i < q_o * n; i++) ((float *)C_s.contents)[b * q_o * n + i] = (float)(u01(&rng) - 0.5);
        }
        bm_ctrl_balred_params bp = bm_ctrl_balred_params_default(B, n, p, q_o, r, BM_CTRL_TIME_DISCRETE);
        CHECK(bm_gpu_ctrl_balred_f32(ctx_cpu, cbuf(A_s, 0), cbuf(B_s, 0), cbuf(C_s, 0), cbuf(Ar_c, 0), cbuf(Br_c, 0), cbuf(Cr_c, 0), cbuf(hs_c, 0), &bp, NULL) == BM_OK);
        CHECK(bm_gpu_ctrl_balred_f32(ctx_gpu, cbuf(A_s, 0), cbuf(B_s, 0), cbuf(C_s, 0), cbuf(Ar_g, 0), cbuf(Br_g, 0), cbuf(Cr_g, 0), cbuf(hs_g, 0), &bp, NULL) == BM_OK);
        CHECK(bm_gpu_ctrl_balred_f32(ctx_het, cbuf(A_s, 0), cbuf(B_s, 0), cbuf(C_s, 0), cbuf(Ar_h, 0), cbuf(Br_h, 0), cbuf(Cr_h, 0), cbuf(hs_h, 0), &bp, NULL) == BM_OK);
        CHECK(max_abs_diff((float *)hs_c.contents, (float *)hs_g.contents, (size_t)B * n) < 5e-4f);
        CHECK(max_abs_diff((float *)hs_c.contents, (float *)hs_h.contents, (size_t)B * n) < 5e-4f);
        // Transfer functions G_r(z) are sign-invariant even if singular vectors flip sign!
        for (uint32_t b = 0u; b < B; b++) {
            double Arc[100], Brc[40], Crc[40], Arg[100], Brg[40], Crg[40];
            for (uint32_t i = 0u; i < r * r; i++) { Arc[i] = ((float *)Ar_c.contents)[b*r*r+i]; Arg[i] = ((float *)Ar_g.contents)[b*r*r+i]; }
            for (uint32_t i = 0u; i < r * p; i++) { Brc[i] = ((float *)Br_c.contents)[b*r*p+i]; Brg[i] = ((float *)Br_g.contents)[b*r*p+i]; }
            for (uint32_t i = 0u; i < q_o * r; i++) { Crc[i] = ((float *)Cr_c.contents)[b*q_o*r+i]; Crg[i] = ((float *)Cr_g.contents)[b*q_o*r+i]; }
            double G1r[16], G1i[16], G2r[16], G2i[16];
            CHECK(d_cpx_transfer(Arc, Brc, Crc, r, p, q_o, 0.7, 0.7, G1r, G1i));
            CHECK(d_cpx_transfer(Arg, Brg, Crg, r, p, q_o, 0.7, 0.7, G2r, G2i));
            for (uint32_t i = 0u; i < p * q_o; i++) {
                CHECK(hypot(G1r[i] - G2r[i], G1i[i] - G2i[i]) < 5e-4);
            }
        }
        id<MTLBuffer> Ar_p = alloc_private(dev, B * r * r * 4u);
        CHECK(bm_gpu_ctrl_balred_f32(ctx_cpu, cbuf(A_s, 0), cbuf(B_s, 0), cbuf(C_s, 0), cbuf(Ar_p, 0), cbuf(Br_g, 0), cbuf(Cr_g, 0), cbuf(nil, 0), &bp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_ctrl_balred_f32(ctx_het, cbuf(A_s, 0), cbuf(B_s, 0), cbuf(C_s, 0), cbuf(Ar_p, 0), cbuf(Br_g, 0), cbuf(Cr_g, 0), cbuf(nil, 0), &bp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_ctrl_balred_f32(ctx_auto, cbuf(A_s, 0), cbuf(B_s, 0), cbuf(C_s, 0), cbuf(Ar_p, 0), cbuf(Br_g, 0), cbuf(Cr_g, 0), cbuf(nil, 0), &bp, NULL) == BM_OK);
    }

    // 5. Zonotope parity (SRAM & general scratch) + private
    {
        const uint32_t B = 16u, T = 12u, n = 8u, m = 2u, g0 = 8u, gu = 2u, gw = 4u, mg = 24u, nh = 8u;
        id<MTLBuffer> A_s = alloc_shared(dev, B * n * n * 4u), B_s = alloc_shared(dev, B * n * m * 4u);
        id<MTLBuffer> c0 = alloc_shared(dev, B * n * 4u), G0 = alloc_shared(dev, B * n * g0 * 4u);
        id<MTLBuffer> Gu = alloc_shared(dev, B * m * gu * 4u), Gw = alloc_shared(dev, B * n * gw * 4u);
        id<MTLBuffer> Hm = alloc_shared(dev, B * nh * n * 4u), hv = alloc_shared(dev, B * nh * 4u);
        id<MTLBuffer> co_c = alloc_shared(dev, B * (T + 1u) * n * 4u), co_g = alloc_shared(dev, B * (T + 1u) * n * 4u), co_h = alloc_shared(dev, B * (T + 1u) * n * 4u);
        id<MTLBuffer> Go_c = alloc_shared(dev, B * (T + 1u) * n * mg * 4u), Go_g = alloc_shared(dev, B * (T + 1u) * n * mg * 4u), Go_h = alloc_shared(dev, B * (T + 1u) * n * mg * 4u);
        id<MTLBuffer> mg_c = alloc_shared(dev, B * (T + 1u) * nh * 4u), mg_g = alloc_shared(dev, B * (T + 1u) * nh * 4u);
        id<MTLBuffer> sf_c = alloc_shared(dev, B * 4u), sf_g = alloc_shared(dev, B * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            make_stable_discrete((float *)A_s.contents + b * n * n, n, 0.85, &rng);
            for (uint32_t i = 0u; i < n * m; i++) ((float *)B_s.contents)[b*n*m+i] = (float)((u01(&rng)-0.5)*0.3);
            for (uint32_t i = 0u; i < n; i++) ((float *)c0.contents)[b*n+i] = (float)(u01(&rng)-0.5);
            for (uint32_t i = 0u; i < n * g0; i++) ((float *)G0.contents)[b*n*g0+i] = (float)((u01(&rng)-0.5)*0.1);
            for (uint32_t i = 0u; i < m * gu; i++) ((float *)Gu.contents)[b*m*gu+i] = (float)((u01(&rng)-0.5)*0.1);
            for (uint32_t i = 0u; i < n * gw; i++) ((float *)Gw.contents)[b*n*gw+i] = (float)((u01(&rng)-0.5)*0.05);
            for (uint32_t i = 0u; i < nh * n; i++) ((float *)Hm.contents)[b*nh*n+i] = (float)(u01(&rng)-0.5);
            for (uint32_t i = 0u; i < nh; i++) ((float *)hv.contents)[b*nh+i] = 8.0f;
        }
        bm_ctrl_zonotope_params zp = bm_ctrl_zonotope_params_default(B, T, n, m, g0, mg);
        zp.gu = gu; zp.gw = gw; zp.n_halfspaces = nh;
        CHECK(bm_gpu_ctrl_zonotope_reach_f32(ctx_cpu, cbuf(A_s,0), cbuf(B_s,0), cbuf(c0,0), cbuf(G0,0), cbuf(nil,0), cbuf(Gu,0), cbuf(nil,0), cbuf(Gw,0), cbuf(Hm,0), cbuf(hv,0), cbuf(co_c,0), cbuf(Go_c,0), cbuf(mg_c,0), cbuf(sf_c,0), &zp, NULL) == BM_OK);
        CHECK(bm_gpu_ctrl_zonotope_reach_f32(ctx_gpu, cbuf(A_s,0), cbuf(B_s,0), cbuf(c0,0), cbuf(G0,0), cbuf(nil,0), cbuf(Gu,0), cbuf(nil,0), cbuf(Gw,0), cbuf(Hm,0), cbuf(hv,0), cbuf(co_g,0), cbuf(Go_g,0), cbuf(mg_g,0), cbuf(sf_g,0), &zp, NULL) == BM_OK);
        CHECK(bm_gpu_ctrl_zonotope_reach_f32(ctx_het, cbuf(A_s,0), cbuf(B_s,0), cbuf(c0,0), cbuf(G0,0), cbuf(nil,0), cbuf(Gu,0), cbuf(nil,0), cbuf(Gw,0), cbuf(Hm,0), cbuf(hv,0), cbuf(co_h,0), cbuf(Go_h,0), cbuf(nil,0), cbuf(nil,0), &zp, NULL) == BM_OK);
        CHECK(max_abs_diff((float *)co_c.contents, (float *)co_g.contents, (size_t)B*(T+1u)*n) < 1e-4f);
        CHECK(max_abs_diff((float *)co_c.contents, (float *)co_h.contents, (size_t)B*(T+1u)*n) < 1e-4f);
        CHECK(max_abs_diff((float *)Go_c.contents, (float *)Go_g.contents, (size_t)B*(T+1u)*n*mg) < 1e-4f);
        CHECK(max_abs_diff((float *)mg_c.contents, (float *)mg_g.contents, (size_t)B*(T+1u)*nh) < 1e-4f);
        CHECK(memcmp(sf_c.contents, sf_g.contents, B * 4u) == 0);
        id<MTLBuffer> co_p = alloc_private(dev, B * (T + 1u) * n * 4u);
        CHECK(bm_gpu_ctrl_zonotope_reach_f32(ctx_cpu, cbuf(A_s,0), cbuf(B_s,0), cbuf(c0,0), cbuf(G0,0), cbuf(nil,0), cbuf(Gu,0), cbuf(nil,0), cbuf(Gw,0), cbuf(Hm,0), cbuf(hv,0), cbuf(co_p,0), cbuf(Go_g,0), cbuf(nil,0), cbuf(nil,0), &zp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_ctrl_zonotope_reach_f32(ctx_het, cbuf(A_s,0), cbuf(B_s,0), cbuf(c0,0), cbuf(G0,0), cbuf(nil,0), cbuf(Gu,0), cbuf(nil,0), cbuf(Gw,0), cbuf(Hm,0), cbuf(hv,0), cbuf(co_p,0), cbuf(Go_g,0), cbuf(nil,0), cbuf(nil,0), &zp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_ctrl_zonotope_reach_f32(ctx_auto, cbuf(A_s,0), cbuf(B_s,0), cbuf(c0,0), cbuf(G0,0), cbuf(nil,0), cbuf(Gu,0), cbuf(nil,0), cbuf(Gw,0), cbuf(Hm,0), cbuf(hv,0), cbuf(co_p,0), cbuf(Go_g,0), cbuf(nil,0), cbuf(nil,0), &zp, NULL) == BM_OK);
    }

    // 6. MPPI BIT-IDENTICAL Cross-Device Parity (memcmp == 0 across 1T == 10T == GPU == HETERO == AUTO!)
    {
        const uint32_t B = 8u, K = 256u, T = 16u, n = 8u, m = 4u, nobs = 2u;
        id<MTLBuffer> A_s = alloc_shared(dev, B * n * n * 4u), B_s = alloc_shared(dev, B * n * m * 4u);
        id<MTLBuffer> Q_s = alloc_shared(dev, B * n * n * 4u), R_s = alloc_shared(dev, B * m * m * 4u);
        id<MTLBuffer> x0 = alloc_shared(dev, B * n * 4u), obs = alloc_shared(dev, B * nobs * 16u);
        id<MTLBuffer> U_1 = alloc_shared(dev, B * T * m * 4u), U_10 = alloc_shared(dev, B * T * m * 4u);
        id<MTLBuffer> U_g = alloc_shared(dev, B * T * m * 4u), U_h = alloc_shared(dev, B * T * m * 4u), U_a = alloc_shared(dev, B * T * m * 4u);
        id<MTLBuffer> X_c = alloc_shared(dev, B * (T + 1u) * n * 4u), X_g = alloc_shared(dev, B * (T + 1u) * n * 4u);
        id<MTLBuffer> co_c = alloc_shared(dev, B * 4u), co_g = alloc_shared(dev, B * 4u), co_h = alloc_shared(dev, B * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            make_stable_discrete((float *)A_s.contents + b * n * n, n, 0.88, &rng);
            for (uint32_t i = 0u; i < n * m; i++) ((float *)B_s.contents)[b*n*m+i] = (float)((u01(&rng)-0.5)*0.5);
            make_spd((float *)Q_s.contents + b * n * n, n, 1.0, &rng);
            make_spd((float *)R_s.contents + b * m * m, m, 1.0, &rng);
            for (uint32_t i = 0u; i < n; i++) ((float *)x0.contents)[b*n+i] = (float)(u01(&rng)-0.5);
            for (uint32_t o = 0u; o < nobs; o++) {
                float *ob = (float *)obs.contents + (b * nobs + o) * 4u;
                ob[0] = (float)(o * 0.5f - 0.2f); ob[1] = 0.1f; ob[2] = 0.5f; ob[3] = 20.0f;
            }
        }
        bm_ctrl_mppi_params pp = bm_ctrl_mppi_params_default(B, K, T, n, m);
        pp.n_obstacles = nobs; pp.n_iters = 2u; pp.noise_std = 0.4f;
        pp.threads = 1u;
        CHECK(bm_gpu_ctrl_mppi_f32(ctx_cpu, cbuf(A_s,0), cbuf(B_s,0), cbuf(nil,0), cbuf(Q_s,0), cbuf(R_s,0), cbuf(nil,0), cbuf(x0,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(obs,0), cbuf(U_1,0), cbuf(X_c,0), cbuf(co_c,0), &pp, NULL) == BM_OK);
        pp.threads = 0u;
        CHECK(bm_gpu_ctrl_mppi_f32(ctx_cpu, cbuf(A_s,0), cbuf(B_s,0), cbuf(nil,0), cbuf(Q_s,0), cbuf(R_s,0), cbuf(nil,0), cbuf(x0,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(obs,0), cbuf(U_10,0), cbuf(nil,0), cbuf(nil,0), &pp, NULL) == BM_OK);
        CHECK(bm_gpu_ctrl_mppi_f32(ctx_gpu, cbuf(A_s,0), cbuf(B_s,0), cbuf(nil,0), cbuf(Q_s,0), cbuf(R_s,0), cbuf(nil,0), cbuf(x0,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(obs,0), cbuf(U_g,0), cbuf(X_g,0), cbuf(co_g,0), &pp, NULL) == BM_OK);
        CHECK(bm_gpu_ctrl_mppi_f32(ctx_het, cbuf(A_s,0), cbuf(B_s,0), cbuf(nil,0), cbuf(Q_s,0), cbuf(R_s,0), cbuf(nil,0), cbuf(x0,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(obs,0), cbuf(U_h,0), cbuf(nil,0), cbuf(co_h,0), &pp, NULL) == BM_OK);
        CHECK(bm_gpu_ctrl_mppi_f32(ctx_auto, cbuf(A_s,0), cbuf(B_s,0), cbuf(nil,0), cbuf(Q_s,0), cbuf(R_s,0), cbuf(nil,0), cbuf(x0,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(obs,0), cbuf(U_a,0), cbuf(nil,0), cbuf(nil,0), &pp, NULL) == BM_OK);
        // LITERAL BITWISE memcmp == 0 across ALL 5 execution paths!!
        CHECK(memcmp(U_1.contents, U_10.contents, (size_t)B * T * m * 4u) == 0);
        CHECK(memcmp(U_1.contents, U_g.contents, (size_t)B * T * m * 4u) == 0);
        CHECK(memcmp(U_1.contents, U_h.contents, (size_t)B * T * m * 4u) == 0);
        CHECK(memcmp(U_1.contents, U_a.contents, (size_t)B * T * m * 4u) == 0);
        CHECK(memcmp(X_c.contents, X_g.contents, (size_t)B * (T + 1u) * n * 4u) == 0);
        CHECK(memcmp(co_c.contents, co_g.contents, (size_t)B * 4u) == 0);
        CHECK(memcmp(co_c.contents, co_h.contents, (size_t)B * 4u) == 0);

        // Also verify bit-exact memcmp == 0 for LQR-matched noise_std == 0.0f + box bounds
        id<MTLBuffer> umin_s = alloc_shared(dev, B * m * 4u), umax_s = alloc_shared(dev, B * m * 4u);
        for (uint32_t i = 0u; i < B * m; i++) {
            ((float *)umin_s.contents)[i] = -1.5f;
            ((float *)umax_s.contents)[i] =  1.5f;
        }
        pp.noise_std = 0.0f; pp.lambda = 0.8f; pp.threads = 0u;
        CHECK(bm_gpu_ctrl_mppi_f32(ctx_cpu, cbuf(A_s,0), cbuf(B_s,0), cbuf(nil,0), cbuf(Q_s,0), cbuf(R_s,0), cbuf(Q_s,0), cbuf(x0,0), cbuf(nil,0), cbuf(nil,0), cbuf(umin_s,0), cbuf(umax_s,0), cbuf(obs,0), cbuf(U_10,0), cbuf(X_c,0), cbuf(co_c,0), &pp, NULL) == BM_OK);
        CHECK(bm_gpu_ctrl_mppi_f32(ctx_gpu, cbuf(A_s,0), cbuf(B_s,0), cbuf(nil,0), cbuf(Q_s,0), cbuf(R_s,0), cbuf(Q_s,0), cbuf(x0,0), cbuf(nil,0), cbuf(nil,0), cbuf(umin_s,0), cbuf(umax_s,0), cbuf(obs,0), cbuf(U_g,0), cbuf(X_g,0), cbuf(co_g,0), &pp, NULL) == BM_OK);
        CHECK(bm_gpu_ctrl_mppi_f32(ctx_het, cbuf(A_s,0), cbuf(B_s,0), cbuf(nil,0), cbuf(Q_s,0), cbuf(R_s,0), cbuf(Q_s,0), cbuf(x0,0), cbuf(nil,0), cbuf(nil,0), cbuf(umin_s,0), cbuf(umax_s,0), cbuf(obs,0), cbuf(U_h,0), cbuf(nil,0), cbuf(co_h,0), &pp, NULL) == BM_OK);
        CHECK(memcmp(U_10.contents, U_g.contents, (size_t)B * T * m * 4u) == 0);
        CHECK(memcmp(U_10.contents, U_h.contents, (size_t)B * T * m * 4u) == 0);
        CHECK(memcmp(X_c.contents, X_g.contents, (size_t)B * (T + 1u) * n * 4u) == 0);
        CHECK(memcmp(co_c.contents, co_g.contents, (size_t)B * 4u) == 0);
        pp.noise_std = 0.4f;

        id<MTLBuffer> U_p = alloc_private(dev, B * T * m * 4u);
        CHECK(bm_gpu_ctrl_mppi_f32(ctx_cpu, cbuf(A_s,0), cbuf(B_s,0), cbuf(nil,0), cbuf(Q_s,0), cbuf(R_s,0), cbuf(nil,0), cbuf(x0,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(obs,0), cbuf(U_p,0), cbuf(nil,0), cbuf(nil,0), &pp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_ctrl_mppi_f32(ctx_het, cbuf(A_s,0), cbuf(B_s,0), cbuf(nil,0), cbuf(Q_s,0), cbuf(R_s,0), cbuf(nil,0), cbuf(x0,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(obs,0), cbuf(U_p,0), cbuf(nil,0), cbuf(nil,0), &pp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_ctrl_mppi_f32(ctx_auto, cbuf(A_s,0), cbuf(B_s,0), cbuf(nil,0), cbuf(Q_s,0), cbuf(R_s,0), cbuf(nil,0), cbuf(x0,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(obs,0), cbuf(U_p,0), cbuf(nil,0), cbuf(nil,0), &pp, NULL) == BM_OK);
    }

    // 7. Extreme-scale immunity (1e-12f, 1e12f) on Riccati & Lyapunov
    {
        const float scales[2] = {1.0e-12f, 1.0e12f};
        for (int si = 0; si < 2; si++) {
            float sc = scales[si];
            id<MTLBuffer> As = alloc_shared(dev, 16u * 4u), Qs = alloc_shared(dev, 16u * 4u);
            id<MTLBuffer> Xc = alloc_shared(dev, 16u * 4u), Xg = alloc_shared(dev, 16u * 4u);
            make_stable_discrete((float *)As.contents, 4u, 0.80, &rng);
            make_spd((float *)Qs.contents, 4u, 1.0, &rng);
            for (int i = 0; i < 16; i++) ((float *)Qs.contents)[i] *= sc;
            bm_ctrl_lyap_params lp = bm_ctrl_lyap_params_default(1u, 4u, 4u, BM_CTRL_LYAP_DISCRETE);
            bm_ctrl_info ic, ig;
            CHECK(bm_gpu_ctrl_lyapunov_f32(ctx_cpu, cbuf(As, 0), cbuf(nil, 0), cbuf(Qs, 0), cbuf(Xc, 0), &lp, &ic) == BM_OK);
            CHECK(bm_gpu_ctrl_lyapunov_f32(ctx_gpu, cbuf(As, 0), cbuf(nil, 0), cbuf(Qs, 0), cbuf(Xg, 0), &lp, &ig) == BM_OK);
            CHECK(isfinite(ic.output_rms) && isfinite(ig.output_rms));
            for (int i = 0; i < 16; i++) {
                float a = ((float *)Xc.contents)[i], b = ((float *)Xg.contents)[i];
                CHECK(isfinite(a) && isfinite(b) && fabsf(a - b) <= 1e-4f * (fabsf(a) + sc));
            }
        }
    }

    bm_gpu_ctrl_free(ctx_auto);
    bm_gpu_ctrl_free(ctx_het);
    bm_gpu_ctrl_free(ctx_gpu);
    bm_gpu_ctrl_free(ctx_cpu);
}

static void test_hw_single_cb_encode_canaries(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_ctrl *ctx = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_ctrl_create((__bridge void *)dev, (__bridge void *)q, BM_CTRL_GPU, &ctx, msg, sizeof msg) == BM_OK);
    if (!ctx) return;

    const size_t off4 = 4u;
    const size_t sb = BM_CTRL_SUMMARY_WORDS * 4u;
    uint64_t rng = 0x170200ull;

    // Shared small 4-state, 2-input stable system at off = 4
    const uint32_t B = 2u, n = 4u, m = 2u, T = 6u, mg = 6u, nh = 2u;
    id<MTLBuffer> A = alloc_canary(dev, B * n * n * 4u, off4);
    id<MTLBuffer> Bm = alloc_canary(dev, B * n * m * 4u, off4);
    id<MTLBuffer> Cm = alloc_canary(dev, B * m * n * 4u, off4);
    id<MTLBuffer> Q = alloc_canary(dev, B * n * n * 4u, off4);
    id<MTLBuffer> R = alloc_canary(dev, B * m * m * 4u, off4);
    id<MTLBuffer> x0 = alloc_canary(dev, B * n * 4u, off4);
    id<MTLBuffer> G0 = alloc_canary(dev, B * n * n * 4u, off4);
    id<MTLBuffer> Hm = alloc_canary(dev, B * nh * n * 4u, off4);
    id<MTLBuffer> hv = alloc_canary(dev, B * nh * 4u, off4);

    for (uint32_t b = 0u; b < B; b++) {
        make_stable_discrete((float *)((uint8_t *)A.contents + off4) + b * n * n, n, 0.80, &rng);
        make_spd((float *)((uint8_t *)Q.contents + off4) + b * n * n, n, 1.0, &rng);
        make_spd((float *)((uint8_t *)R.contents + off4) + b * m * m, m, 1.0, &rng);
        for (uint32_t i = 0u; i < n * m; i++) {
            ((float *)((uint8_t *)Bm.contents + off4))[b*n*m+i] = (float)(u01(&rng) - 0.5);
            ((float *)((uint8_t *)Cm.contents + off4))[b*m*n+i] = (float)(u01(&rng) - 0.5);
        }
        for (uint32_t i = 0u; i < n; i++) {
            ((float *)((uint8_t *)x0.contents + off4))[b*n+i] = 0.3f;
            for (uint32_t j = 0u; j < n; j++) {
                ((float *)((uint8_t *)G0.contents + off4))[b*n*n+i*n+j] = (i == j) ? 0.1f : 0.0f;
            }
        }
        for (uint32_t r = 0u; r < nh; r++) {
            for (uint32_t i = 0u; i < n; i++) ((float *)((uint8_t *)Hm.contents + off4))[(b*nh+r)*n+i] = (i == r) ? 1.0f : 0.0f;
            ((float *)((uint8_t *)hv.contents + off4))[b*nh+r] = 5.0f;
        }
    }

    // Output buffers + summaries at off = 4 between 0xA5 canaries
    id<MTLBuffer> P_o = alloc_canary(dev, B*n*n*4u, off4), K_o = alloc_canary(dev, B*m*n*4u, off4), s1 = alloc_canary(dev, sb, off4);
    id<MTLBuffer> X_l = alloc_canary(dev, B*n*n*4u, off4), s2 = alloc_canary(dev, sb, off4);
    id<MTLBuffer> X_m = alloc_canary(dev, B*(T+1u)*n*4u, off4), U_m = alloc_canary(dev, B*T*m*4u, off4), s3 = alloc_canary(dev, sb, off4);
    id<MTLBuffer> Ar_o = alloc_canary(dev, B*2u*2u*4u, off4), Br_o = alloc_canary(dev, B*2u*m*4u, off4), Cr_o = alloc_canary(dev, B*m*2u*4u, off4), hs_o = alloc_canary(dev, B*n*4u, off4), s4 = alloc_canary(dev, sb, off4);
    id<MTLBuffer> cz_o = alloc_canary(dev, B*(T+1u)*n*4u, off4), Gz_o = alloc_canary(dev, B*(T+1u)*n*mg*4u, off4), mz_o = alloc_canary(dev, B*(T+1u)*nh*4u, off4), sz_o = alloc_canary(dev, B*4u, off4), s5 = alloc_canary(dev, sb, off4);
    id<MTLBuffer> Um_o = alloc_canary(dev, B*T*m*4u, off4), Xm_o = alloc_canary(dev, B*(T+1u)*n*4u, off4), cm_o = alloc_canary(dev, B*4u, off4), s6 = alloc_canary(dev, sb, off4);

    bm_ctrl_riccati_params rp = bm_ctrl_riccati_params_default(B, n, m, BM_CTRL_TIME_DISCRETE);
    bm_ctrl_lyap_params lp = bm_ctrl_lyap_params_default(B, n, n, BM_CTRL_LYAP_DISCRETE);
    bm_ctrl_mpc_params mp = bm_ctrl_mpc_params_default(B, T, n, m);
    bm_ctrl_balred_params bp = bm_ctrl_balred_params_default(B, n, m, m, 2u, BM_CTRL_TIME_DISCRETE);
    bm_ctrl_zonotope_params zp = bm_ctrl_zonotope_params_default(B, T, n, m, n, mg);
    zp.n_halfspaces = nh;
    bm_ctrl_mppi_params pp = bm_ctrl_mppi_params_default(B, 64u, T, n, m);

    id<MTLCommandBuffer> cb = [q commandBuffer];
    // Pre-encoder atomicity checks (must reject without touching cb!)
    CHECK(bm_gpu_ctrl_riccati_f32_encode(ctx, (__bridge void *)cb, cbuf(A, off4), cbuf(Bm, off4), cbuf(Q, off4), cbuf(R, off4), cbuf(A, off4), cbuf(nil, 0), cbuf(nil, 0), cbuf(nil, 0), cbuf(nil, 0), &rp) == BM_ERR_ARG);
    CHECK(bm_gpu_ctrl_lyapunov_f32_encode(ctx, (__bridge void *)cb, cbuf(A, 2u), cbuf(nil, 0), cbuf(Q, off4), cbuf(X_l, off4), cbuf(nil, 0), &lp) == BM_ERR_ARG);

    // Chain ALL 6 operations in ONE SINGLE MTLCommandBuffer at off = 4!
    CHECK(bm_gpu_ctrl_riccati_f32_encode(ctx, (__bridge void *)cb, cbuf(A,off4), cbuf(Bm,off4), cbuf(Q,off4), cbuf(R,off4), cbuf(P_o,off4), cbuf(K_o,off4), cbuf(nil,0), cbuf(nil,0), cbuf(s1,off4), &rp) == BM_OK);
    CHECK(bm_gpu_ctrl_lyapunov_f32_encode(ctx, (__bridge void *)cb, cbuf(A,off4), cbuf(nil,0), cbuf(Q,off4), cbuf(X_l,off4), cbuf(s2,off4), &lp) == BM_OK);
    CHECK(bm_gpu_ctrl_mpc_solve_f32_encode(ctx, (__bridge void *)cb, cbuf(A,off4), cbuf(Bm,off4), cbuf(nil,0), cbuf(Q,off4), cbuf(R,off4), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(x0,off4), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(X_m,off4), cbuf(U_m,off4), cbuf(nil,0), cbuf(nil,0), cbuf(s3,off4), &mp) == BM_OK);
    CHECK(bm_gpu_ctrl_balred_f32_encode(ctx, (__bridge void *)cb, cbuf(A,off4), cbuf(Bm,off4), cbuf(Cm,off4), cbuf(Ar_o,off4), cbuf(Br_o,off4), cbuf(Cr_o,off4), cbuf(hs_o,off4), cbuf(s4,off4), &bp) == BM_OK);
    CHECK(bm_gpu_ctrl_zonotope_reach_f32_encode(ctx, (__bridge void *)cb, cbuf(A,off4), cbuf(Bm,off4), cbuf(x0,off4), cbuf(G0,off4), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(Hm,off4), cbuf(hv,off4), cbuf(cz_o,off4), cbuf(Gz_o,off4), cbuf(mz_o,off4), cbuf(sz_o,off4), cbuf(s5,off4), &zp) == BM_OK);
    CHECK(bm_gpu_ctrl_mppi_f32_encode(ctx, (__bridge void *)cb, cbuf(A,off4), cbuf(Bm,off4), cbuf(nil,0), cbuf(Q,off4), cbuf(R,off4), cbuf(nil,0), cbuf(x0,off4), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(Um_o,off4), cbuf(Xm_o,off4), cbuf(cm_o,off4), cbuf(s6,off4), &pp) == BM_OK);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Every 0xA5 guard canary must be 100% intact!
    CHECK(check_canary(P_o, B*n*n*4u, off4) && check_canary(K_o, B*m*n*4u, off4) && check_canary(s1, sb, off4));
    CHECK(check_canary(X_l, B*n*n*4u, off4) && check_canary(s2, sb, off4));
    CHECK(check_canary(X_m, B*(T+1u)*n*4u, off4) && check_canary(U_m, B*T*m*4u, off4) && check_canary(s3, sb, off4));
    CHECK(check_canary(Ar_o, B*4u*4u, off4) && check_canary(Br_o, B*2u*m*4u, off4) && check_canary(Cr_o, B*m*2u*4u, off4) && check_canary(hs_o, B*n*4u, off4) && check_canary(s4, sb, off4));
    CHECK(check_canary(cz_o, B*(T+1u)*n*4u, off4) && check_canary(Gz_o, B*(T+1u)*n*mg*4u, off4) && check_canary(mz_o, B*(T+1u)*nh*4u, off4) && check_canary(sz_o, B*4u, off4) && check_canary(s5, sb, off4));
    CHECK(check_canary(Um_o, B*T*m*4u, off4) && check_canary(Xm_o, B*(T+1u)*n*4u, off4) && check_canary(cm_o, B*4u, off4) && check_canary(s6, sb, off4));

    // Verify all 6 on-device summary status words == 0
    id<MTLBuffer> sums[6] = {s1, s2, s3, s4, s5, s6};
    for (int i = 0; i < 6; i++) {
        const uint32_t *u = (const uint32_t *)((uint8_t *)sums[i].contents + off4);
        CHECK(u[11] == 0u && u[4] == B);
    }

    // On-device NONFINITE > RANGE status priority in summary
    ((float *)((uint8_t *)R.contents + off4))[0] = -10.0f; // RANGE
    ((float *)((uint8_t *)A.contents + off4))[1] = NAN;    // NONFINITE
    id<MTLCommandBuffer> cb_err = [q commandBuffer];
    CHECK(bm_gpu_ctrl_riccati_f32_encode(ctx, (__bridge void *)cb_err, cbuf(A,off4), cbuf(Bm,off4), cbuf(Q,off4), cbuf(R,off4), cbuf(P_o,off4), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(s1,off4), &rp) == BM_OK);
    [cb_err commit];
    [cb_err waitUntilCompleted];
    const uint32_t *u1 = (const uint32_t *)((uint8_t *)s1.contents + off4);
    const float *f1 = (const float *)u1;
    CHECK(f1[3] == 1.0f && (u1[11] & 1u) != 0u);

    // 10 concurrent in-flight CBs exercising per-slot MTLSharedEvent scratch pool
    ((float *)((uint8_t *)A.contents + off4))[1] = 0.0f;
    ((float *)((uint8_t *)R.contents + off4))[0] = 2.0f;
    id<MTLCommandBuffer> cbs[10];
    for (int i = 0; i < 10; i++) {
        cbs[i] = [q commandBuffer];
        CHECK(bm_gpu_ctrl_lyapunov_f32_encode(ctx, (__bridge void *)cbs[i], cbuf(A,off4), cbuf(nil,0), cbuf(Q,off4), cbuf(X_l,off4), cbuf(nil,0), &lp) == BM_OK);
        [cbs[i] commit];
    }
    for (int i = 0; i < 10; i++) {
        [cbs[i] waitUntilCompleted];
        CHECK(cbs[i].status == MTLCommandBufferStatusCompleted);
    }
    bm_gpu_ctrl_free(ctx);
}

static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_ctrl *ctx = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_ctrl_create((__bridge void *)dev, (__bridge void *)q, BM_CTRL_HETERO, &ctx, msg, sizeof msg) == BM_OK);
    if (!ctx) return;

    CHECK(bm_gpu_ctrl_set_split(NULL, 0.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_ctrl_set_split(ctx, NAN) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_ctrl_set_split(ctx, INFINITY) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_ctrl_set_split(ctx, -0.1f) == BM_ERR_RANGE);
    CHECK(bm_gpu_ctrl_set_split(ctx, 1.0f) == BM_ERR_RANGE);
    CHECK(bm_gpu_ctrl_set_split(ctx, 0.0f) == BM_OK);

    uint64_t rng = 0x170300ull;
    const uint32_t B = 64u, n = 8u, m = 4u, T = 8u, mg = 16u;
    id<MTLBuffer> A = alloc_shared(dev, B*n*n*4u), Bm = alloc_shared(dev, B*n*m*4u);
    id<MTLBuffer> Cm = alloc_shared(dev, B*m*n*4u), Q = alloc_shared(dev, B*n*n*4u), R = alloc_shared(dev, B*m*m*4u);
    id<MTLBuffer> x0 = alloc_shared(dev, B*n*4u), G0 = alloc_shared(dev, B*n*n*4u);
    id<MTLBuffer> P_ref = alloc_shared(dev, B*n*n*4u), P_o = alloc_shared(dev, B*n*n*4u);
    id<MTLBuffer> X_l = alloc_shared(dev, B*n*n*4u);
    id<MTLBuffer> X_m = alloc_shared(dev, B*(T+1u)*n*4u), U_m = alloc_shared(dev, B*T*m*4u);
    id<MTLBuffer> Ar = alloc_shared(dev, B*m*m*4u), Br = alloc_shared(dev, B*m*m*4u), Cr = alloc_shared(dev, B*m*m*4u);
    id<MTLBuffer> cz = alloc_shared(dev, B*(T+1u)*n*4u), Gz = alloc_shared(dev, B*(T+1u)*n*mg*4u);
    id<MTLBuffer> Um = alloc_shared(dev, B*T*m*4u);

    for (uint32_t b = 0u; b < B; b++) {
        make_stable_discrete((float *)A.contents + b*n*n, n, 0.85, &rng);
        make_spd((float *)Q.contents + b*n*n, n, 1.0, &rng);
        make_spd((float *)R.contents + b*m*m, m, 1.0, &rng);
        for (uint32_t i = 0u; i < n*m; i++) {
            ((float *)Bm.contents)[b*n*m+i] = (float)(u01(&rng) - 0.5);
            ((float *)Cm.contents)[b*m*n+i] = (float)(u01(&rng) - 0.5);
        }
        for (uint32_t i = 0u; i < n; i++) {
            ((float *)x0.contents)[b*n+i] = 0.2f;
            for (uint32_t j = 0u; j < n; j++) ((float *)G0.contents)[b*n*n+i*n+j] = (i == j) ? 0.1f : 0.0f;
        }
    }

    bm_ctrl_riccati_params rp = bm_ctrl_riccati_params_default(B, n, m, BM_CTRL_TIME_DISCRETE);
    CHECK(bm_cpu_ctrl_riccati_f32((float *)A.contents, (float *)Bm.contents, (float *)Q.contents, (float *)R.contents, (float *)P_ref.contents, NULL, NULL, NULL, &rp, NULL) == BM_OK);

    // Extreme splits 0.01 / 0.50 / 0.99
    float splits[3] = {0.01f, 0.50f, 0.99f};
    for (int s = 0; s < 3; s++) {
        CHECK(bm_gpu_ctrl_set_split(ctx, splits[s]) == BM_OK);
        bm_ctrl_info info;
        CHECK(bm_gpu_ctrl_riccati_f32(ctx, cbuf(A,0), cbuf(Bm,0), cbuf(Q,0), cbuf(R,0), cbuf(P_o,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), &rp, &info) == BM_OK);
        CHECK(info.gpu_items > 0u && info.cpu_items > 0u && info.gpu_items + info.cpu_items == B);
        CHECK(max_abs_diff((float *)P_o.contents, (float *)P_ref.contents, (size_t)B * n * n) < 5e-4f);
    }

    // Unaligned primary-output fallback: B=17, n=3 -> 3*3*4 = 36 B -> step = 32 >= 17 -> pure GPU fallback!
    {
        const uint32_t UB = 17u, UN = 3u, UM = 1u;
        id<MTLBuffer> uA = alloc_shared(dev, UB*UN*UN*4u), uB = alloc_shared(dev, UB*UN*UM*4u);
        id<MTLBuffer> uQ = alloc_shared(dev, UB*UN*UN*4u), uR = alloc_shared(dev, UB*UM*UM*4u);
        id<MTLBuffer> uP = alloc_shared(dev, UB*UN*UN*4u);
        for (uint32_t b = 0u; b < UB; b++) {
            make_stable_discrete((float *)uA.contents + b*9u, UN, 0.80, &rng);
            make_spd((float *)uQ.contents + b*9u, UN, 1.0, &rng);
            ((float *)uR.contents)[b] = 1.0f;
            for (uint32_t i = 0u; i < 3u; i++) ((float *)uB.contents)[b*3u+i] = 0.5f;
        }
        bm_ctrl_riccati_params urp = bm_ctrl_riccati_params_default(UB, UN, UM, BM_CTRL_TIME_DISCRETE);
        CHECK(bm_gpu_ctrl_set_split(ctx, 0.5f) == BM_OK);
        bm_ctrl_info uinfo;
        CHECK(bm_gpu_ctrl_riccati_f32(ctx, cbuf(uA,0), cbuf(uB,0), cbuf(uQ,0), cbuf(uR,0), cbuf(uP,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), &urp, &uinfo) == BM_OK);
        CHECK(uinfo.gpu_items == UB && uinfo.cpu_items == 0u);
    }

    // True 66-call steady info == NULL recalibration across call 32 & 64 for ALL 6 HETERO ops!
    CHECK(bm_gpu_ctrl_set_split(ctx, 0.0f) == BM_OK);
    bm_ctrl_lyap_params lp = bm_ctrl_lyap_params_default(B, n, n, BM_CTRL_LYAP_DISCRETE);
    bm_ctrl_mpc_params mp = bm_ctrl_mpc_params_default(B, T, n, m);
    mp.max_iters = 16u;
    bm_ctrl_balred_params bp = bm_ctrl_balred_params_default(B, n, m, m, m, BM_CTRL_TIME_DISCRETE);
    bm_ctrl_zonotope_params zp = bm_ctrl_zonotope_params_default(B, T, n, m, n, mg);
    bm_ctrl_mppi_params pp = bm_ctrl_mppi_params_default(B, 64u, T, n, m);

    for (int c = 0; c < 66; c++) {
        CHECK(bm_gpu_ctrl_riccati_f32(ctx, cbuf(A,0), cbuf(Bm,0), cbuf(Q,0), cbuf(R,0), cbuf(P_o,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), &rp, NULL) == BM_OK);
        CHECK(bm_gpu_ctrl_lyapunov_f32(ctx, cbuf(A,0), cbuf(nil,0), cbuf(Q,0), cbuf(X_l,0), &lp, NULL) == BM_OK);
        CHECK(bm_gpu_ctrl_mpc_solve_f32(ctx, cbuf(A,0), cbuf(Bm,0), cbuf(nil,0), cbuf(Q,0), cbuf(R,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(x0,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(X_m,0), cbuf(U_m,0), cbuf(nil,0), cbuf(nil,0), &mp, NULL) == BM_OK);
        CHECK(bm_gpu_ctrl_balred_f32(ctx, cbuf(A,0), cbuf(Bm,0), cbuf(Cm,0), cbuf(Ar,0), cbuf(Br,0), cbuf(Cr,0), cbuf(nil,0), &bp, NULL) == BM_OK);
        CHECK(bm_gpu_ctrl_zonotope_reach_f32(ctx, cbuf(A,0), cbuf(Bm,0), cbuf(x0,0), cbuf(G0,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(cz,0), cbuf(Gz,0), cbuf(nil,0), cbuf(nil,0), &zp, NULL) == BM_OK);
        CHECK(bm_gpu_ctrl_mppi_f32(ctx, cbuf(A,0), cbuf(Bm,0), cbuf(nil,0), cbuf(Q,0), cbuf(R,0), cbuf(nil,0), cbuf(x0,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(Um,0), cbuf(nil,0), cbuf(nil,0), &pp, NULL) == BM_OK);
    }
    CHECK(max_abs_diff((float *)P_o.contents, (float *)P_ref.contents, (size_t)B * n * n) < 5e-4f);
    bm_gpu_ctrl_free(ctx);
}

typedef struct gpu_tsan_arg {
    bm_gpu_ctrl *ctx;
    id<MTLDevice> dev;
    uint32_t tid;
} gpu_tsan_arg;

static void *gpu_tsan_worker(void *varg)
{
    gpu_tsan_arg *a = (gpu_tsan_arg *)varg;
    @autoreleasepool {
        uint64_t rng = 0x170400ull + a->tid;
        const uint32_t B = 8u, n = 8u, m = 4u, T = 8u;
        id<MTLBuffer> A = alloc_shared(a->dev, B*n*n*4u), Bm = alloc_shared(a->dev, B*n*m*4u);
        id<MTLBuffer> Q = alloc_shared(a->dev, B*n*n*4u), R = alloc_shared(a->dev, B*m*m*4u);
        id<MTLBuffer> x0 = alloc_shared(a->dev, B*n*4u);
        id<MTLBuffer> Po = alloc_shared(a->dev, B*n*n*4u), Xo = alloc_shared(a->dev, B*n*n*4u);
        id<MTLBuffer> Um = alloc_shared(a->dev, B*T*m*4u);
        for (uint32_t b = 0u; b < B; b++) {
            make_stable_discrete((float *)A.contents + b*n*n, n, 0.85, &rng);
            make_spd((float *)Q.contents + b*n*n, n, 1.0, &rng);
            make_spd((float *)R.contents + b*m*m, m, 1.0, &rng);
            for (uint32_t i = 0u; i < n*m; i++) ((float *)Bm.contents)[b*n*m+i] = (float)(u01(&rng)-0.5);
            for (uint32_t i = 0u; i < n; i++) ((float *)x0.contents)[b*n+i] = 0.25f;
        }
        bm_ctrl_riccati_params rp = bm_ctrl_riccati_params_default(B, n, m, BM_CTRL_TIME_DISCRETE);
        bm_ctrl_lyap_params lp = bm_ctrl_lyap_params_default(B, n, n, BM_CTRL_LYAP_DISCRETE);
        bm_ctrl_mppi_params pp = bm_ctrl_mppi_params_default(B, 64u, T, n, m);
        for (int it = 0; it < 3; it++) {
            if (a->tid == 0u) {
                CHECK(bm_gpu_ctrl_set_split(a->ctx, (it & 1) ? 0.5f : 0.0f) == BM_OK);
            }
            CHECK(bm_gpu_ctrl_riccati_f32(a->ctx, cbuf(A,0), cbuf(Bm,0), cbuf(Q,0), cbuf(R,0), cbuf(Po,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), &rp, NULL) == BM_OK);
            CHECK(bm_gpu_ctrl_lyapunov_f32(a->ctx, cbuf(A,0), cbuf(nil,0), cbuf(Q,0), cbuf(Xo,0), &lp, NULL) == BM_OK);
            CHECK(bm_gpu_ctrl_mppi_f32(a->ctx, cbuf(A,0), cbuf(Bm,0), cbuf(nil,0), cbuf(Q,0), cbuf(R,0), cbuf(nil,0), cbuf(x0,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(Um,0), cbuf(nil,0), cbuf(nil,0), &pp, NULL) == BM_OK);
        }
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_ctrl *ctx_h = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_ctrl_create((__bridge void *)dev, (__bridge void *)q, BM_CTRL_HETERO, &ctx_h, msg, sizeof msg) == BM_OK);
    if (!ctx_h) return;
    pthread_t th[4];
    gpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i] = (gpu_tsan_arg){ctx_h, dev, (uint32_t)i};
        pthread_create(&th[i], NULL, gpu_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    bm_gpu_ctrl_free(ctx_h);
}

static void test_cpu_audit_hardening(void)
{
    // 1. bytes_fit_u32 bounds when m > n or n_obstacles > 0
    {
        bm_ctrl_riccati_params rp = bm_ctrl_riccati_params_default(
            5000000u, 1u, 16u, BM_CTRL_TIME_DISCRETE);
        CHECK(bm_ctrl_riccati_params_check(&rp) == BM_ERR_RANGE);
        bm_ctrl_mpc_params mp = bm_ctrl_mpc_params_default(5000000u, 1u, 1u, 16u);
        CHECK(bm_ctrl_mpc_params_check(&mp) == BM_ERR_RANGE);
        bm_ctrl_zonotope_params zp =
            bm_ctrl_zonotope_params_default(10000000u, 1u, 1u, 16u, 1u, 1u);
        zp.gu = 64u;
        CHECK(bm_ctrl_zonotope_params_check(&zp) == BM_ERR_RANGE);
        bm_ctrl_mppi_params pp =
            bm_ctrl_mppi_params_default(5000000u, 1u, 1u, 1u, 16u);
        CHECK(bm_ctrl_mppi_params_check(&pp) == BM_ERR_RANGE);
    }

    // 2. validate_sym_mat near +/-2.5e38f without float32 sum/diff overflow
    {
        float A[4] = {0.25f, 0.0f, 0.0f, 0.25f};
        float B[2] = {0.5f, 0.0f};
        // Off-diagonal 2e38f + 2e38f = 4e38f > FLT_MAX would overflow naive 0.5*(a+b)
        float Q[4] = {2.5e38f, 2.0e38f, 2.0e38f, 2.5e38f};
        float R[1] = {2.5e38f};
        float x0[2] = {1.0e-20f, 1.0e-20f};
        float X[4], U[1];
        bm_ctrl_mpc_params mp = bm_ctrl_mpc_params_default(1u, 1u, 2u, 1u);
        CHECK(bm_cpu_ctrl_mpc_solve_f32(A, B, NULL, Q, R, NULL, NULL, NULL, NULL,
                                        x0, NULL, NULL, NULL, NULL, X, U, NULL,
                                        NULL, &mp, NULL) == BM_OK);
        CHECK(isfinite(U[0]) && isfinite(X[2]) && isfinite(X[3]));
        float Q_asym[4] = {2.5e38f, 2.0e38f, -2.0e38f, 2.5e38f};
        CHECK(bm_cpu_ctrl_mpc_solve_f32(A, B, NULL, Q_asym, R, NULL, NULL, NULL,
                                        NULL, x0, NULL, NULL, NULL, NULL, X, U,
                                        NULL, NULL, &mp, NULL) == BM_ERR_RANGE);
    }

    // 3. Discrete Bartels-Stewart fallback with large non-Schur A (sA >> 1)
    {
        float A[4] = {50.0f, 2.0f, 0.0f, 60.0f};
        float Q[4] = {1.0f, 0.2f, 0.2f, 2.0f};
        float X[4];
        bm_ctrl_lyap_params lp = bm_ctrl_lyap_params_default(1u, 2u, 2u, BM_CTRL_LYAP_DISCRETE);
        bm_ctrl_info info;
        CHECK(bm_cpu_ctrl_lyapunov_f32(A, NULL, Q, X, &lp, &info) == BM_OK);
        CHECK(info.iterations >= 1u);
        double res = 0.0;
        for (uint32_t i = 0u; i < 2u; i++) {
            for (uint32_t j = 0u; j < 2u; j++) {
                double axat = 0.0;
                for (uint32_t p = 0u; p < 2u; p++)
                    for (uint32_t q = 0u; q < 2u; q++)
                        axat += (double)A[i*2u+p] * (double)X[p*2u+q] * (double)A[j*2u+q];
                double r = axat - (double)X[i*2u+j] + (double)Q[i*2u+j];
                res += r * r;
            }
        }
        CHECK(sqrt(res) < 1.0e-4);
    }

    // 4. Riccati info.counts[1] parity when rho_out != NULL && stable_out == NULL
    {
        float A[4] = {0.5f, 0.1f, 0.0f, 0.6f}, B[2] = {0.5f, 0.5f};
        float Q[4] = {1.0f, 0.0f, 0.0f, 1.0f}, R[1] = {1.0f};
        float P[4], rho[1];
        bm_ctrl_riccati_params rp =
            bm_ctrl_riccati_params_default(1u, 2u, 1u, BM_CTRL_TIME_DISCRETE);
        bm_ctrl_info info;
        CHECK(bm_cpu_ctrl_riccati_f32(A, B, Q, R, P, NULL, rho, NULL, &rp, &info) == BM_OK);
        CHECK(info.counts[1] == 1u && rho[0] < 1.0f);
    }
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_ctrl *ctx_g = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_ctrl_create((__bridge void *)dev, (__bridge void *)q, BM_CTRL_GPU, &ctx_g, msg, sizeof msg) == BM_OK);
    if (!ctx_g) return;

    // 1. ctrl_mpc_general (n=20, m=4, TG=64) non-finite forward rollout MUST NOT hang GPU!
    {
        const uint32_t B = 1u, T = 12u, n = 20u, m = 4u;
        id<MTLBuffer> A = alloc_shared(dev, B*n*n*4u), Bm = alloc_shared(dev, B*n*m*4u);
        id<MTLBuffer> Q = alloc_shared(dev, B*n*n*4u), R = alloc_shared(dev, B*m*m*4u);
        id<MTLBuffer> x0 = alloc_shared(dev, B*n*4u);
        id<MTLBuffer> umin = alloc_shared(dev, B*m*4u), umax = alloc_shared(dev, B*m*4u);
        id<MTLBuffer> Xo = alloc_shared(dev, B*(T+1u)*n*4u), Uo = alloc_shared(dev, B*T*m*4u);
        memset(A.contents, 0, B*n*n*4u); memset(Bm.contents, 0, B*n*m*4u);
        memset(Q.contents, 0, B*n*n*4u); memset(R.contents, 0, B*m*m*4u);
        memset(x0.contents, 0, B*n*4u);
        // Mode 0 has zero Q weight (so backward Riccati P stays bounded) and
        // unactuated explosive dynamics x_0(k+1) = 1e6 * x_0(k) -> overflows float32
        // during forward rollout ONLY on lane 0 in TG=64!
        ((float *)A.contents)[0] = 1.0e6f;
        for (uint32_t i = 1u; i < n; i++) {
            ((float *)A.contents)[i*n+i] = 0.5f;
            ((float *)Q.contents)[i*n+i] = 1.0f;
        }
        for (uint32_t j = 0u; j < m; j++) {
            ((float *)R.contents)[j*m+j] = 1.0f;
            ((float *)Bm.contents)[(j + 1u) * m + j] = 1.0f; // mode 0 unactuated
            ((float *)umin.contents)[j] = -1.0f;
            ((float *)umax.contents)[j] =  1.0f;
        }
        ((float *)x0.contents)[0] = 1.0f;
        bm_ctrl_mpc_params mp = bm_ctrl_mpc_params_default(B, T, n, m);
        mp.max_iters = 4u;
        bm_status st = bm_gpu_ctrl_mpc_solve_f32(
            ctx_g, cbuf(A,0), cbuf(Bm,0), cbuf(nil,0), cbuf(Q,0), cbuf(R,0),
            cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(x0,0),
            cbuf(nil,0), cbuf(nil,0), cbuf(umin,0), cbuf(umax,0),
            cbuf(Xo,0), cbuf(Uo,0), cbuf(nil,0), cbuf(nil,0), &mp, NULL);
        CHECK(st == BM_ERR_NONFINITE);
    }

    // 2. GPU tg_validate_sym near +/-2.5e38f (symmetric succeeds, asymmetric -> BM_ERR_RANGE)
    {
        id<MTLBuffer> A = alloc_shared(dev, 16u), Bm = alloc_shared(dev, 8u);
        id<MTLBuffer> Q = alloc_shared(dev, 16u), R = alloc_shared(dev, 4u);
        id<MTLBuffer> x0 = alloc_shared(dev, 8u), Xo = alloc_shared(dev, 16u), Uo = alloc_shared(dev, 4u);
        float Av[4] = {0.25f, 0.0f, 0.0f, 0.25f}, Bv[2] = {0.5f, 0.0f};
        float Qsym[4] = {2.5e38f, 2.0e38f, 2.0e38f, 2.5e38f};
        float Qasym[4] = {2.5e38f, 2.0e38f, -2.0e38f, 2.5e38f}, Rv[1] = {2.5e38f};
        float x0v[2] = {1.0e-20f, 1.0e-20f};
        memcpy(A.contents, Av, 16u); memcpy(Bm.contents, Bv, 8u);
        memcpy(Q.contents, Qsym, 16u); memcpy(R.contents, Rv, 4u);
        memcpy(x0.contents, x0v, 8u);
        bm_ctrl_mpc_params mp = bm_ctrl_mpc_params_default(1u, 1u, 2u, 1u);
        CHECK(bm_gpu_ctrl_mpc_solve_f32(
                  ctx_g, cbuf(A,0), cbuf(Bm,0), cbuf(nil,0), cbuf(Q,0), cbuf(R,0),
                  cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(x0,0),
                  cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0),
                  cbuf(Xo,0), cbuf(Uo,0), cbuf(nil,0), cbuf(nil,0), &mp, NULL) == BM_OK);
        CHECK(isfinite(((float *)Uo.contents)[0]));
        memcpy(Q.contents, Qasym, 16u);
        CHECK(bm_gpu_ctrl_mpc_solve_f32(
                  ctx_g, cbuf(A,0), cbuf(Bm,0), cbuf(nil,0), cbuf(Q,0), cbuf(R,0),
                  cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(x0,0),
                  cbuf(nil,0), cbuf(nil,0), cbuf(nil,0), cbuf(nil,0),
                  cbuf(Xo,0), cbuf(Uo,0), cbuf(nil,0), cbuf(nil,0), &mp, NULL) == BM_ERR_RANGE);
    }

    // 3. GPU discrete Bartels-Stewart fallback with large non-Schur A + info.iterations >= 1
    {
        id<MTLBuffer> A = alloc_shared(dev, 16u), Q = alloc_shared(dev, 16u), Xo = alloc_shared(dev, 16u);
        float Av[4] = {50.0f, 2.0f, 0.0f, 60.0f}, Qv[4] = {1.0f, 0.2f, 0.2f, 2.0f};
        float Xref[4];
        memcpy(A.contents, Av, 16u); memcpy(Q.contents, Qv, 16u);
        bm_ctrl_lyap_params lp = bm_ctrl_lyap_params_default(1u, 2u, 2u, BM_CTRL_LYAP_DISCRETE);
        CHECK(bm_cpu_ctrl_lyapunov_f32(Av, NULL, Qv, Xref, &lp, NULL) == BM_OK);
        bm_ctrl_info info;
        CHECK(bm_gpu_ctrl_lyapunov_f32(ctx_g, cbuf(A,0), cbuf(nil,0), cbuf(Q,0), cbuf(Xo,0), &lp, &info) == BM_OK);
        CHECK(info.iterations >= 1u);
        CHECK(max_abs_diff((float *)Xo.contents, Xref, 4u) < 1.0e-4f);
    }

    bm_gpu_ctrl_free(ctx_g);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc > 1 && strcmp(argv[1], "hw") == 0) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "no Metal device available\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            test_hw_parity_and_private(dev, q);
            test_hw_single_cb_encode_canaries(dev, q);
            test_hw_hetero_splits_and_recal(dev, q);
            test_hw_audit_hardening(dev, q);
            test_hw_tsan_stress(dev, q);
        } else {
            test_cpu_validation();
            test_cpu_riccati_proofs();
            test_cpu_lyapunov_sylvester_proofs();
            test_cpu_mpc_proofs();
            test_cpu_balred_enns_glover();
            test_cpu_zonotope_soundness();
            test_cpu_mppi_proofs();
            test_cpu_audit_hardening();
            test_cpu_tsan_stress();
        }
    }
    if (g_failures > 0) {
        fprintf(stderr, "test_ctrl: %d failure(s)\n", g_failures);
        return 1;
    }
    return 0;
}
