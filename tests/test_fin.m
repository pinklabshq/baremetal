// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <complex.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/fin.h>

static int g_failed = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: " fmt "\n", __FILE__, __LINE__,       \
                    ##__VA_ARGS__);                                            \
            g_failed = 1;                                                      \
        }                                                                      \
    } while (0)

#define FIN_PI_D 3.14159265358979323846264338327950288
#define FIN_INV_SQRT2_D 0.707106781186547524400844362104849039
#define FIN_INV_SQRT2PI_D 0.398942280401432677939946059934381868

static uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static double rand_f64(uint64_t *s, double lo, double hi)
{
    double u = (double)(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
    return lo + u * (hi - lo);
}

static float rand_f32(uint64_t *s, float lo, float hi)
{
    return (float)rand_f64(s, (double)lo, (double)hi);
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Reference Math & Analytical Proofs
// ---------------------------------------------------------------------------

static double norm_cdf_d(double x)
{
    return 0.5 * erfc(-x * FIN_INV_SQRT2_D);
}

static double norm_pdf_d(double x)
{
    return FIN_INV_SQRT2PI_D * exp(-0.5 * x * x);
}

typedef struct ref_bsm_out {
    double price;
    double delta;
    double gamma;
    double vega;
    double theta;
    double rho;
} ref_bsm_out;

static ref_bsm_out ref_bsm_f64(double spot, double strike, double rate,
                               double div_yield, double vol, double maturity,
                               int is_put)
{
    ref_bsm_out o;
    double nan_v = (double)NAN;
    o.price = o.delta = o.gamma = o.vega = o.theta = o.rho = nan_v;
    if (!(spot > 0.0 && strike > 0.0 && vol > 0.0 && maturity > 0.0) ||
        !isfinite(spot) || !isfinite(strike) || !isfinite(rate) ||
        !isfinite(div_yield) || !isfinite(vol) || !isfinite(maturity)) {
        return o;
    }
    double sqrt_t = sqrt(maturity);
    double sig_sqt = vol * sqrt_t;
    double d1 = (log(spot) - log(strike) +
                 (rate - div_yield + 0.5 * vol * vol) * maturity) /
                sig_sqt;
    double d2 = d1 - sig_sqt;
    double df_r = exp(-rate * maturity);
    double df_q = exp(-div_yield * maturity);
    double nd1 = norm_cdf_d(d1);
    double nd2 = norm_cdf_d(d2);
    double nmd1 = norm_cdf_d(-d1);
    double nmd2 = norm_cdf_d(-d2);
    double pdf = norm_pdf_d(d1);

    if (!is_put) {
        o.price = spot * df_q * nd1 - strike * df_r * nd2;
        o.delta = df_q * nd1;
        o.theta = -(spot * df_q * pdf * vol) / (2.0 * sqrt_t) -
                  rate * strike * df_r * nd2 + div_yield * spot * df_q * nd1;
        o.rho = strike * maturity * df_r * nd2;
    } else {
        o.price = strike * df_r * nmd2 - spot * df_q * nmd1;
        o.delta = -df_q * nmd1;
        o.theta = -(spot * df_q * pdf * vol) / (2.0 * sqrt_t) +
                  rate * strike * df_r * nmd2 - div_yield * spot * df_q * nmd1;
        o.rho = -strike * maturity * df_r * nmd2;
    }
    o.gamma = (df_q * pdf) / (spot * sig_sqt);
    o.vega = spot * df_q * pdf * sqrt_t;
    return o;
}

// Reiner-Rubinstein (1991) closed-form continuous down-and-out call (H < K, H < S)
static double ref_down_out_call_f64(double spot, double strike, double barrier,
                                    double rate, double div_yield, double vol,
                                    double maturity)
{
    if (spot <= barrier) {
        return 0.0;
    }
    double c_van =
        ref_bsm_f64(spot, strike, rate, div_yield, vol, maturity, 0).price;
    double lam = (rate - div_yield) / (vol * vol) + 0.5;
    double s_ref = (barrier * barrier) / spot;
    double c_img =
        ref_bsm_f64(s_ref, strike, rate, div_yield, vol, maturity, 0).price;
    double factor = pow(barrier / spot, 2.0 * lam - 2.0);
    return c_van - factor * c_img;
}

// Reiner-Rubinstein (1991) closed-form continuous up-and-out put (H > K, H > S)
static double ref_up_out_put_f64(double spot, double strike, double barrier,
                                 double rate, double div_yield, double vol,
                                 double maturity)
{
    if (spot >= barrier) {
        return 0.0;
    }
    double p_van =
        ref_bsm_f64(spot, strike, rate, div_yield, vol, maturity, 1).price;
    double lam = (rate - div_yield) / (vol * vol) + 0.5;
    double s_ref = (barrier * barrier) / spot;
    double p_img =
        ref_bsm_f64(s_ref, strike, rate, div_yield, vol, maturity, 1).price;
    double factor = pow(barrier / spot, 2.0 * lam - 2.0);
    return p_van - factor * p_img;
}

// Converged pure-double Cox-Ross-Rubinstein binomial tree for American options.
static double ref_crr_american_f64(double spot, double strike, double rate,
                                   double div_yield, double vol,
                                   double maturity, int is_put, uint32_t steps)
{
    double dt = maturity / (double)steps;
    double u = exp(vol * sqrt(dt));
    double d = 1.0 / u;
    double disc = exp(-rate * dt);
    double p = (exp((rate - div_yield) * dt) - d) / (u - d);
    double *v = (double *)malloc((size_t)(steps + 1u) * sizeof(double));
    for (uint32_t j = 0u; j <= steps; j++) {
        double st = spot * pow(u, (double)j) * pow(d, (double)(steps - j));
        double pay = is_put ? (strike - st) : (st - strike);
        v[j] = pay > 0.0 ? pay : 0.0;
    }
    for (int step = (int)steps - 1; step >= 0; step--) {
        for (uint32_t j = 0u; j <= (uint32_t)step; j++) {
            double cont = disc * (p * v[j + 1u] + (1.0 - p) * v[j]);
            double st = spot * pow(u, (double)j) *
                        pow(d, (double)((uint32_t)step - j));
            double pay = is_put ? (strike - st) : (st - strike);
            if (pay < 0.0) {
                pay = 0.0;
            }
            v[j] = cont > pay ? cont : pay;
        }
    }
    double res = v[0];
    free(v);
    return res;
}

// Albrecher et al. (2007) "Little Heston Trap" exact semi-analytic Heston
// Fourier integral in double precision via composite 16-point Gauss-Legendre.
static double ref_heston_fourier_f64(double spot, double strike, double rate,
                                     double div_yield, double v0, double kappa,
                                     double eta, double sigma_v, double rho,
                                     double maturity, int is_put)
{
    static const double gl_x[8] = {
        0.09501250983763744019, 0.28160355077925891323,
        0.45801677765722738634, 0.61787624440264374845,
        0.75540440835500303390, 0.86563120238783174388,
        0.94457502307323257608, 0.98940093499164993260,
    };
    static const double gl_w[8] = {
        0.18945061045506849629, 0.18260341504492358887,
        0.16915651939500253819, 0.14959598881657673208,
        0.12462897125553387205, 0.09515851168249278481,
        0.06225352393864789286, 0.02715245941175409485,
    };
    static const double breaks[7] = {0.0, 0.5, 2.0, 8.0, 25.0, 80.0, 240.0};
    const double ln_s = log(spot);
    const double ln_k = log(strike);
    const double sig2 = sigma_v * sigma_v;
    double p_val[2] = {0.0, 0.0};

    for (int j = 0; j < 2; j++) {
        double b_j = (j == 0) ? (kappa - rho * sigma_v) : kappa;
        double u_j = (j == 0) ? 0.5 : -0.5;
        double integral = 0.0;
        for (int seg = 0; seg < 6; seg++) {
            const int n_sub = 16;
            double a0 = breaks[seg];
            double h = (breaks[seg + 1] - breaks[seg]) / (double)n_sub;
            for (int sub = 0; sub < n_sub; sub++) {
                double lo = a0 + (double)sub * h;
                double mid = lo + 0.5 * h;
                double half = 0.5 * h;
                for (int q = 0; q < 8; q++) {
                    for (int sgn = -1; sgn <= 1; sgn += 2) {
                        double phi = mid + (double)sgn * half * gl_x[q];
                        double complex iphi = I * phi;
                        double complex xi = b_j - rho * sigma_v * iphi;
                        double complex disc =
                            xi * xi - sig2 * (2.0 * u_j * iphi - phi * phi);
                        double complex d = csqrt(disc);
                        if (creal(d) < 0.0) {
                            d = -d;
                        }
                        double complex g_trap = (xi - d) / (xi + d);
                        double complex emd = cexp(-d * maturity);
                        double complex one_m_gemd = 1.0 - g_trap * emd;
                        double complex D_term =
                            ((xi - d) / sig2) * ((1.0 - emd) / one_m_gemd);
                        double complex C_term =
                            iphi * (rate - div_yield) * maturity +
                            (kappa * eta / sig2) *
                                ((xi - d) * maturity -
                                 2.0 * clog(one_m_gemd / (1.0 - g_trap)));
                        double complex cf =
                            cexp(C_term + D_term * v0 + iphi * (ln_s - ln_k));
                        double val = creal(cf / iphi);
                        integral += half * gl_w[q] * val;
                    }
                }
            }
        }
        p_val[j] = 0.5 + integral / FIN_PI_D;
    }

    double call_p = spot * exp(-div_yield * maturity) * p_val[0] -
                    strike * exp(-rate * maturity) * p_val[1];
    if (!is_put) {
        return call_p;
    }
    return call_p - spot * exp(-div_yield * maturity) +
           strike * exp(-rate * maturity);
}

// Pure-double reference for 1D CN + Rannacher PDE
static void ref_pde1d_f64(const bm_fin_pde1d_contract *c, uint32_t n_s,
                          uint32_t n_t, double *price_out, double *delta_out,
                          double *gamma_out)
{
    double spot = (double)c->spot;
    double strike = (double)c->strike;
    double rate = (double)c->rate;
    double q = (double)c->div_yield;
    double vol = (double)c->vol;
    double T = (double)c->maturity;
    double b = (double)c->barrier;
    uint32_t is_put = c->is_put;
    uint32_t ex = c->exercise;
    uint32_t bt = c->barrier_type;

    if ((bt == BM_FIN_BARRIER_DOWN_OUT && spot <= b) ||
        (bt == BM_FIN_BARRIER_UP_OUT && spot >= b)) {
        *price_out = 0.0;
        if (delta_out) {
            *delta_out = 0.0;
        }
        if (gamma_out) {
            *gamma_out = 0.0;
        }
        return;
    }

    double x_spot = log(spot);
    double x_strike = log(strike);
    double mu = rate - q - 0.5 * vol * vol;
    double sig_sqt = vol * sqrt(T);
    double half_w = fmax(5.5 * sig_sqt, 0.5);
    double x_lo = x_spot < x_strike ? x_spot : x_strike;
    double x_hi = x_spot > x_strike ? x_spot : x_strike;
    double x_min = c->s_min > 0.0f ? log((double)c->s_min)
                                   : (x_lo - half_w - fmax(-mu * T, 0.0));
    double x_max = c->s_max > 0.0f ? log((double)c->s_max)
                                   : (x_hi + half_w + fmax(mu * T, 0.0));
    if (bt == BM_FIN_BARRIER_DOWN_OUT) {
        x_min = log(b);
    } else if (bt == BM_FIN_BARRIER_UP_OUT) {
        x_max = log(b);
    }
    double dx = (x_max - x_min) / (double)(n_s - 1u);
    double dt = T / (double)n_t;
    double alpha = 0.5 * vol * vol / (dx * dx);
    double beta = mu / (2.0 * dx);
    double L_lo, L_mid, L_hi;
    if (fabs(beta) <= alpha) {
        L_lo = alpha - beta;
        L_mid = -2.0 * alpha - rate;
        L_hi = alpha + beta;
    } else if (mu >= 0.0) {
        double up = mu / dx;
        L_lo = alpha;
        L_mid = -2.0 * alpha - up - rate;
        L_hi = alpha + up;
    } else {
        double dn = -mu / dx;
        L_lo = alpha + dn;
        L_mid = -2.0 * alpha - dn - rate;
        L_hi = alpha;
    }

    double *v = (double *)malloc((size_t)n_s * sizeof(double));
    double *pay = (double *)malloc((size_t)n_s * sizeof(double));
    double *rhs = (double *)malloc((size_t)n_s * sizeof(double));
    double *cp = (double *)malloc((size_t)n_s * sizeof(double));
    double *dp = (double *)malloc((size_t)n_s * sizeof(double));

    for (uint32_t i = 0u; i < n_s; i++) {
        double sv = exp(x_min + (double)i * dx);
        double pv = is_put ? (strike - sv) : (sv - strike);
        if (pv < 0.0) {
            pv = 0.0;
        }
        if ((bt == BM_FIN_BARRIER_DOWN_OUT && i == 0u) ||
            (bt == BM_FIN_BARRIER_UP_OUT && i == n_s - 1u)) {
            pv = 0.0;
        }
        pay[i] = pv;
        v[i] = pv;
    }

    double s_lo_v = exp(x_min);
    double s_hi_v = exp(x_max);
    uint32_t total = n_t + 1u;
    double tau = 0.0;
    for (uint32_t step = 0u; step < total; step++) {
        double step_dt = step < 2u ? (0.5 * dt) : dt;
        double theta = step < 2u ? 1.0 : 0.5;
        tau += step_dt;
        double b_lo = 0.0, b_hi = 0.0;
        if (bt != BM_FIN_BARRIER_DOWN_OUT && is_put) {
            b_lo = ex == BM_FIN_AMERICAN
                       ? fmax(strike - s_lo_v, 0.0)
                       : fmax(strike * exp(-rate * tau) -
                                  s_lo_v * exp(-q * tau),
                              0.0);
        }
        if (bt != BM_FIN_BARRIER_UP_OUT && !is_put) {
            b_hi = ex == BM_FIN_AMERICAN
                       ? fmax(s_hi_v - strike, 0.0)
                       : fmax(s_hi_v * exp(-q * tau) -
                                  strike * exp(-rate * tau),
                              0.0);
        }

        double a_l = -theta * step_dt * L_lo;
        double b_l = 1.0 - theta * step_dt * L_mid;
        double c_l = -theta * step_dt * L_hi;
        double a_r = (1.0 - theta) * step_dt * L_lo;
        double b_r = 1.0 + (1.0 - theta) * step_dt * L_mid;
        double c_r = (1.0 - theta) * step_dt * L_hi;

        for (uint32_t i = 1u; i + 1u < n_s; i++) {
            rhs[i] = a_r * v[i - 1u] + b_r * v[i] + c_r * v[i + 1u];
        }
        rhs[1u] -= a_l * b_lo;
        rhs[n_s - 2u] -= c_l * b_hi;

        uint32_t m = n_s - 2u;
        if (ex == BM_FIN_EUROPEAN) {
            cp[0] = c_l / b_l;
            dp[0] = rhs[1u] / b_l;
            for (uint32_t j = 1u; j < m; j++) {
                double denom = b_l - a_l * cp[j - 1u];
                cp[j] = (j + 1u < m) ? (c_l / denom) : 0.0;
                dp[j] = (rhs[j + 1u] - a_l * dp[j - 1u]) / denom;
            }
            v[0] = b_lo;
            v[n_s - 1u] = b_hi;
            v[n_s - 2u] = dp[m - 1u];
            for (int j = (int)m - 2; j >= 0; j--) {
                v[j + 1] = dp[j] - cp[j] * v[j + 2];
            }
        } else {
            // Exact Brennan-Schwartz in double
            v[0] = b_lo;
            v[n_s - 1u] = b_hi;
            if (is_put) {
                cp[m - 1u] = b_l;
                dp[m - 1u] = rhs[n_s - 2u];
                for (int j = (int)m - 2; j >= 0; j--) {
                    double mult = c_l / cp[j + 1];
                    cp[j] = b_l - mult * a_l;
                    dp[j] = rhs[j + 1] - mult * dp[j + 1];
                }
                double v0 = dp[0] / cp[0];
                v[1u] = v0 > pay[1u] ? v0 : pay[1u];
                for (uint32_t j = 1u; j < m; j++) {
                    double vj = (dp[j] - a_l * v[j]) / cp[j];
                    v[j + 1u] = vj > pay[j + 1u] ? vj : pay[j + 1u];
                }
            } else {
                cp[0] = b_l;
                dp[0] = rhs[1u];
                for (uint32_t j = 1u; j < m; j++) {
                    double mult = a_l / cp[j - 1u];
                    cp[j] = b_l - mult * c_l;
                    dp[j] = rhs[j + 1u] - mult * dp[j - 1u];
                }
                double vm = dp[m - 1u] / cp[m - 1u];
                v[n_s - 2u] = vm > pay[n_s - 2u] ? vm : pay[n_s - 2u];
                for (int j = (int)m - 2; j >= 0; j--) {
                    double vj = (dp[j] - c_l * v[j + 2]) / cp[j];
                    v[j + 1] = vj > pay[j + 1] ? vj : pay[j + 1];
                }
            }
        }
    }

    double pos = (x_spot - x_min) / dx;
    int idx = (int)floor(pos);
    if (idx < 1) {
        idx = 1;
    }
    if (idx > (int)n_s - 3) {
        idx = (int)n_s - 3;
    }
    double t = pos - (double)idx;
    double y0 = v[idx - 1], y1 = v[idx], y2 = v[idx + 1], y3 = v[idx + 2];
    double w0 = -t * (t - 1.0) * (t - 2.0) / 6.0;
    double w1 = (t + 1.0) * (t - 1.0) * (t - 2.0) * 0.5;
    double w2 = -(t + 1.0) * t * (t - 2.0) * 0.5;
    double w3 = (t + 1.0) * t * (t - 1.0) / 6.0;
    double price = w0 * y0 + w1 * y1 + w2 * y2 + w3 * y3;
    double dw0 = -(3.0 * t * t - 6.0 * t + 2.0) / 6.0;
    double dw1 = (3.0 * t * t - 4.0 * t - 1.0) * 0.5;
    double dw2 = -(3.0 * t * t - 2.0 * t - 2.0) * 0.5;
    double dw3 = (3.0 * t * t - 1.0) / 6.0;
    double dv_dx = (dw0 * y0 + dw1 * y1 + dw2 * y2 + dw3 * y3) / dx;
    double d2w0 = -(t - 1.0);
    double d2w1 = 3.0 * t - 2.0;
    double d2w2 = -(3.0 * t - 1.0);
    double d2w3 = t;
    double d2v_dx2 = (d2w0 * y0 + d2w1 * y1 + d2w2 * y2 + d2w3 * y3) / (dx * dx);
    *price_out = price;
    if (delta_out) {
        *delta_out = dv_dx / spot;
    }
    if (gamma_out) {
        *gamma_out = (d2v_dx2 - dv_dx) / (spot * spot);
    }

    free(v);
    free(pay);
    free(rhs);
    free(cp);
    free(dp);
}

// Pure-double Philox4x32-10 matching CPU/GPU bit-for-bit
static void ref_philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2,
                              uint32_t c3, uint32_t k0, uint32_t k1,
                              uint32_t out[4])
{
    for (int r = 0; r < 10; r++) {
        uint64_t p0 = (uint64_t)0xD2511F53u * (uint64_t)c0;
        uint64_t p1 = (uint64_t)0xCD9E8D57u * (uint64_t)c2;
        uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        uint32_t n1 = (uint32_t)p1;
        uint32_t n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        uint32_t n3 = (uint32_t)p0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

static void ref_box_muller_4(const uint32_t u[4], double z[4])
{
    const double scale = 1.0 / 8388608.0;
    double u0 = ((double)(u[0] >> 9) + 0.5) * scale;
    double u1 = ((double)(u[1] >> 9) + 0.5) * scale;
    double u2 = ((double)(u[2] >> 9) + 0.5) * scale;
    double u3 = ((double)(u[3] >> 9) + 0.5) * scale;
    double r0 = sqrt(-2.0 * log(u0));
    double a0 = 2.0 * FIN_PI_D * u1;
    double r1 = sqrt(-2.0 * log(u2));
    double a1 = 2.0 * FIN_PI_D * u3;
    z[0] = r0 * cos(a0);
    z[1] = r0 * sin(a0);
    z[2] = r1 * cos(a1);
    z[3] = r1 * sin(a1);
}

// Pure-double reference for 2D Heston Craig-Sneyd ADI
static double ref_heston_adi_f64(const bm_fin_heston_contract *c,
                                 const bm_fin_heston_desc *desc)
{
    const uint32_t n_s = desc->n_s;
    const uint32_t n_v = desc->n_v;
    const uint32_t n_t = desc->n_t;
    const double theta_cn = desc->theta == 0.0f ? 0.5 : (double)desc->theta;
    const double spot = (double)c->spot;
    const double strike = (double)c->strike;
    const double r = (double)c->rate;
    const double q = (double)c->div_yield;
    const double v0 = (double)c->v0;
    const double kappa = (double)c->kappa;
    const double eta = (double)c->eta;
    const double sig_v = (double)c->sigma_v;
    const double rho = (double)c->rho;
    const double T = (double)c->maturity;
    const uint32_t is_put = c->is_put;
    const uint32_t ex = c->exercise;

    double x_spot = log(spot);
    double x_c = log(strike);
    double v_ref = fmax(v0, eta);
    double sig_rt = sqrt(v_ref * T);
    double w = c->s_span > 0.0f
                   ? (double)c->s_span
                   : fmax(4.5 * sig_rt + 1.5 * sig_v * sqrt(T), 2.5);
    double x_min = fmin(x_spot, x_c) - w;
    double x_max = fmax(x_spot, x_c) + w;
    double c_s = fmax(0.25, 0.4 * sig_rt);
    double v_max = (double)c->v_max;
    if (v_max == 0.0) {
        v_max = fmax(fmax(10.0 * v0, 10.0 * eta), 5.0);
    }
    double c_v = fmax(v_max / 50.0, fmin(v0, eta));
    if (c_v < 1e-3 * v_max) {
        c_v = 1e-3 * v_max;
    }

    double *xg = (double *)malloc((size_t)n_s * sizeof(double));
    double *vg = (double *)malloc((size_t)n_v * sizeof(double));
    double xi_lo = asinh((x_min - x_c) / c_s);
    double xi_hi = asinh((x_max - x_c) / c_s);
    for (uint32_t i = 0u; i < n_s; i++) {
        double u = (double)i / (double)(n_s - 1u);
        xg[i] = x_c + c_s * sinh(xi_lo + u * (xi_hi - xi_lo));
    }
    double eta_hi = asinh(v_max / c_v);
    for (uint32_t j = 0u; j < n_v; j++) {
        double u = (double)j / (double)(n_v - 1u);
        vg[j] = (j == 0u) ? 0.0 : (c_v * sinh(u * eta_hi));
    }

    double *xd1l = (double *)calloc(n_s, sizeof(double));
    double *xd1m = (double *)calloc(n_s, sizeof(double));
    double *xd1r = (double *)calloc(n_s, sizeof(double));
    double *xd2l = (double *)calloc(n_s, sizeof(double));
    double *xd2m = (double *)calloc(n_s, sizeof(double));
    double *xd2r = (double *)calloc(n_s, sizeof(double));
    for (uint32_t i = 1u; i + 1u < n_s; i++) {
        double hm = xg[i] - xg[i - 1u];
        double hp = xg[i + 1u] - xg[i];
        double hs = hm + hp;
        xd1l[i] = -hp / (hm * hs);
        xd1m[i] = (hp - hm) / (hm * hp);
        xd1r[i] = hm / (hp * hs);
        xd2l[i] = 2.0 / (hm * hs);
        xd2m[i] = -2.0 / (hm * hp);
        xd2r[i] = 2.0 / (hp * hs);
    }

    double *vd1l = (double *)calloc(n_v, sizeof(double));
    double *vd1m = (double *)calloc(n_v, sizeof(double));
    double *vd1r = (double *)calloc(n_v, sizeof(double));
    double *va = (double *)calloc(n_v, sizeof(double));
    double *vb = (double *)calloc(n_v, sizeof(double));
    double *vc = (double *)calloc(n_v, sizeof(double));
    {
        double drift0 = kappa * eta;
        double dv0 = vg[1] - vg[0];
        va[0] = 0.0;
        vb[0] = -drift0 / dv0 - 0.5 * r;
        vc[0] = drift0 / dv0;
        vd1l[0] = 0.0;
        vd1m[0] = -1.0 / dv0;
        vd1r[0] = 1.0 / dv0;
    }
    for (uint32_t j = 1u; j + 1u < n_v; j++) {
        double hm = vg[j] - vg[j - 1u];
        double hp = vg[j + 1u] - vg[j];
        double hs = hm + hp;
        double d1l = -hp / (hm * hs);
        double d1m = (hp - hm) / (hm * hp);
        double d1r = hm / (hp * hs);
        double d2l = 2.0 / (hm * hs);
        double d2m = -2.0 / (hm * hp);
        double d2r = 2.0 / (hp * hs);
        vd1l[j] = d1l;
        vd1m[j] = d1m;
        vd1r[j] = d1r;
        double diff = 0.5 * sig_v * sig_v * vg[j];
        double drift = kappa * (eta - vg[j]);
        double al = diff * d2l + drift * d1l;
        double ar = diff * d2r + drift * d1r;
        if (al >= 0.0 && ar >= 0.0) {
            va[j] = al;
            vb[j] = diff * d2m + drift * d1m - 0.5 * r;
            vc[j] = ar;
        } else if (drift >= 0.0) {
            va[j] = diff * d2l;
            vb[j] = diff * d2m - drift / hp - 0.5 * r;
            vc[j] = diff * d2r + drift / hp;
        } else {
            va[j] = diff * d2l - drift / hm;
            vb[j] = diff * d2m + drift / hm - 0.5 * r;
            vc[j] = diff * d2r;
        }
    }
    va[n_v - 1u] = 0.0;
    vb[n_v - 1u] = -0.5 * r;
    vc[n_v - 1u] = 0.0;

    size_t nv_ns = (size_t)n_v * (size_t)n_s;
    double *u_cur = (double *)malloc(nv_ns * sizeof(double));
    double *y0 = (double *)malloc(nv_ns * sizeof(double));
    double *y1 = (double *)malloc(nv_ns * sizeof(double));
    double *y2 = (double *)malloc(nv_ns * sizeof(double));
    double *lam = (double *)calloc(nv_ns, sizeof(double));
    double *pay = (double *)malloc(n_s * sizeof(double));
    double *a1a = (double *)malloc(nv_ns * sizeof(double));
    double *a1b = (double *)malloc(nv_ns * sizeof(double));
    double *a1c = (double *)malloc(nv_ns * sizeof(double));

    for (uint32_t i = 0u; i < n_s; i++) {
        double sv = exp(xg[i]);
        double pv = is_put ? (strike - sv) : (sv - strike);
        pay[i] = pv > 0.0 ? pv : 0.0;
    }
    for (uint32_t j = 0u; j < n_v; j++) {
        double vj = vg[j];
        double diff_x = 0.5 * vj;
        double drift_x = r - q - 0.5 * vj;
        for (uint32_t i = 0u; i < n_s; i++) {
            u_cur[(size_t)j * n_s + i] = pay[i];
            if (i == 0u || i == n_s - 1u) {
                a1a[(size_t)j * n_s + i] = 0.0;
                a1b[(size_t)j * n_s + i] = 0.0;
                a1c[(size_t)j * n_s + i] = 0.0;
            } else {
                double al = diff_x * xd2l[i] + drift_x * xd1l[i];
                double ar = diff_x * xd2r[i] + drift_x * xd1r[i];
                double am = diff_x * xd2m[i] + drift_x * xd1m[i] - 0.5 * r;
                if (al < 0.0 || ar < 0.0) {
                    double hm = xg[i] - xg[i - 1u];
                    double hp = xg[i + 1u] - xg[i];
                    if (drift_x >= 0.0) {
                        al = diff_x * xd2l[i];
                        am = diff_x * xd2m[i] - drift_x / hp - 0.5 * r;
                        ar = diff_x * xd2r[i] + drift_x / hp;
                    } else {
                        al = diff_x * xd2l[i] - drift_x / hm;
                        am = diff_x * xd2m[i] + drift_x / hm - 0.5 * r;
                        ar = diff_x * xd2r[i];
                    }
                }
                a1a[(size_t)j * n_s + i] = al;
                a1b[(size_t)j * n_s + i] = am;
                a1c[(size_t)j * n_s + i] = ar;
            }
        }
    }

    double *cp = (double *)malloc((n_s > n_v ? n_s : n_v) * sizeof(double));
    double *dp = (double *)malloc((n_s > n_v ? n_s : n_v) * sizeof(double));
    double s_lo_v = exp(xg[0]);
    double s_hi_v = exp(xg[n_s - 1u]);
    double dt = T / (double)n_t;
    double tau = 0.0;
    uint32_t total = n_t + 1u;

    for (uint32_t step = 0u; step < total; step++) {
        double step_dt = step < 2u ? (0.5 * dt) : dt;
        double th = step < 2u ? 1.0 : theta_cn;
        tau += step_dt;
        double b_lo = 0.0, b_hi = 0.0;
        if (is_put) {
            double a = fmax(strike * exp(-r * tau) - s_lo_v * exp(-q * tau),
                            0.0);
            if (ex == BM_FIN_AMERICAN) {
                a = fmax(a, fmax(strike - s_lo_v, 0.0));
            }
            b_lo = a;
        } else {
            double a = fmax(s_hi_v * exp(-q * tau) - strike * exp(-r * tau),
                            0.0);
            if (ex == BM_FIN_AMERICAN) {
                a = fmax(a, fmax(s_hi_v - strike, 0.0));
            }
            b_hi = a;
        }

        // Explicit predictor y0
        for (uint32_t j = 0u; j < n_v; j++) {
            for (uint32_t i = 0u; i < n_s; i++) {
                size_t idx = (size_t)j * n_s + i;
                if (i == 0u) {
                    y0[idx] = b_lo;
                    continue;
                }
                if (i == n_s - 1u) {
                    y0[idx] = b_hi;
                    continue;
                }
                double a1u = a1a[idx] * u_cur[idx - 1u] +
                             a1b[idx] * u_cur[idx] +
                             a1c[idx] * u_cur[idx + 1u];
                double a2u = vb[j] * u_cur[idx];
                if (j > 0u) {
                    a2u += va[j] * u_cur[idx - n_s];
                }
                if (j + 1u < n_v) {
                    a2u += vc[j] * u_cur[idx + n_s];
                }
                double a0u = 0.0;
                if (j > 0u && j + 1u < n_v) {
                    double dx_m = xd1l[i] * u_cur[idx - n_s - 1u] +
                                  xd1m[i] * u_cur[idx - n_s] +
                                  xd1r[i] * u_cur[idx - n_s + 1u];
                    double dx_0 = xd1l[i] * u_cur[idx - 1u] +
                                  xd1m[i] * u_cur[idx] +
                                  xd1r[i] * u_cur[idx + 1u];
                    double dx_p = xd1l[i] * u_cur[idx + n_s - 1u] +
                                  xd1m[i] * u_cur[idx + n_s] +
                                  xd1r[i] * u_cur[idx + n_s + 1u];
                    a0u = rho * sig_v * vg[j] *
                          (vd1l[j] * dx_m + vd1m[j] * dx_0 + vd1r[j] * dx_p);
                }
                double val = u_cur[idx] + step_dt * (a0u + a1u + a2u);
                if (ex == BM_FIN_AMERICAN) {
                    val += step_dt * lam[idx];
                }
                y0[idx] = val;
            }
        }

        // First x-sweep -> y1
        for (uint32_t j = 0u; j < n_v; j++) {
            y1[(size_t)j * n_s + 0u] = b_lo;
            y1[(size_t)j * n_s + n_s - 1u] = b_hi;
            uint32_t m = n_s - 2u;
            for (uint32_t k = 0u; k < m; k++) {
                uint32_t i = k + 1u;
                size_t idx = (size_t)j * n_s + i;
                double al = -th * step_dt * a1a[idx];
                double bl = 1.0 - th * step_dt * a1b[idx];
                double cl = -th * step_dt * a1c[idx];
                double a1u = a1a[idx] * u_cur[idx - 1u] +
                             a1b[idx] * u_cur[idx] +
                             a1c[idx] * u_cur[idx + 1u];
                double rhs = y0[idx] - th * step_dt * a1u;
                if (k == 0u) {
                    rhs -= al * b_lo;
                }
                if (k + 1u == m) {
                    rhs -= cl * b_hi;
                }
                if (k == 0u) {
                    cp[0] = cl / bl;
                    dp[0] = rhs / bl;
                } else {
                    double denom = bl - al * cp[k - 1u];
                    cp[k] = (k + 1u < m) ? (cl / denom) : 0.0;
                    dp[k] = (rhs - al * dp[k - 1u]) / denom;
                }
            }
            y1[(size_t)j * n_s + n_s - 2u] = dp[m - 1u];
            for (int k = (int)m - 2; k >= 0; k--) {
                y1[(size_t)j * n_s + (uint32_t)k + 1u] =
                    dp[k] - cp[k] * y1[(size_t)j * n_s + (uint32_t)k + 2u];
            }
        }

        // First v-sweep -> y2
        for (uint32_t i = 0u; i < n_s; i++) {
            if (i == 0u || i == n_s - 1u) {
                for (uint32_t j = 0u; j < n_v; j++) {
                    y2[(size_t)j * n_s + i] = i == 0u ? b_lo : b_hi;
                }
                continue;
            }
            for (uint32_t j = 0u; j < n_v; j++) {
                size_t idx = (size_t)j * n_s + i;
                double al = -th * step_dt * va[j];
                double bl = 1.0 - th * step_dt * vb[j];
                double cl = -th * step_dt * vc[j];
                double a2u = vb[j] * u_cur[idx];
                if (j > 0u) a2u += va[j] * u_cur[idx - n_s];
                if (j + 1u < n_v) a2u += vc[j] * u_cur[idx + n_s];
                double rhs = y1[idx] - th * step_dt * a2u;
                if (j == 0u) {
                    cp[0] = cl / bl;
                    dp[0] = rhs / bl;
                } else {
                    double denom = bl - al * cp[j - 1u];
                    cp[j] = (j + 1u < n_v) ? (cl / denom) : 0.0;
                    dp[j] = (rhs - al * dp[j - 1u]) / denom;
                }
            }
            y2[(size_t)(n_v - 1u) * n_s + i] = dp[n_v - 1u];
            for (int j = (int)n_v - 2; j >= 0; j--) {
                y2[(size_t)j * n_s + i] =
                    dp[j] - cp[j] * y2[(size_t)(j + 1) * n_s + i];
            }
        }

        // Mixed-derivative corrector -> y0
        for (uint32_t j = 1u; j + 1u < n_v; j++) {
            for (uint32_t i = 1u; i + 1u < n_s; i++) {
                size_t idx = (size_t)j * n_s + i;
                double d_m =
                    xd1l[i] * (y2[idx - n_s - 1u] - u_cur[idx - n_s - 1u]) +
                    xd1m[i] * (y2[idx - n_s] - u_cur[idx - n_s]) +
                    xd1r[i] * (y2[idx - n_s + 1u] - u_cur[idx - n_s + 1u]);
                double d_0 = xd1l[i] * (y2[idx - 1u] - u_cur[idx - 1u]) +
                             xd1m[i] * (y2[idx] - u_cur[idx]) +
                             xd1r[i] * (y2[idx + 1u] - u_cur[idx + 1u]);
                double d_p =
                    xd1l[i] * (y2[idx + n_s - 1u] - u_cur[idx + n_s - 1u]) +
                    xd1m[i] * (y2[idx + n_s] - u_cur[idx + n_s]) +
                    xd1r[i] * (y2[idx + n_s + 1u] - u_cur[idx + n_s + 1u]);
                double a0d = rho * sig_v * vg[j] *
                             (vd1l[j] * d_m + vd1m[j] * d_0 + vd1r[j] * d_p);
                y0[idx] += 0.5 * step_dt * a0d;
            }
        }

        // Second x-sweep -> y1
        for (uint32_t j = 0u; j < n_v; j++) {
            y1[(size_t)j * n_s + 0u] = b_lo;
            y1[(size_t)j * n_s + n_s - 1u] = b_hi;
            uint32_t m = n_s - 2u;
            for (uint32_t k = 0u; k < m; k++) {
                uint32_t i = k + 1u;
                size_t idx = (size_t)j * n_s + i;
                double al = -th * step_dt * a1a[idx];
                double bl = 1.0 - th * step_dt * a1b[idx];
                double cl = -th * step_dt * a1c[idx];
                double a1u = a1a[idx] * u_cur[idx - 1u] +
                             a1b[idx] * u_cur[idx] +
                             a1c[idx] * u_cur[idx + 1u];
                double rhs = y0[idx] - th * step_dt * a1u;
                if (k == 0u) {
                    rhs -= al * b_lo;
                }
                if (k + 1u == m) {
                    rhs -= cl * b_hi;
                }
                if (k == 0u) {
                    cp[0] = cl / bl;
                    dp[0] = rhs / bl;
                } else {
                    double denom = bl - al * cp[k - 1u];
                    cp[k] = (k + 1u < m) ? (cl / denom) : 0.0;
                    dp[k] = (rhs - al * dp[k - 1u]) / denom;
                }
            }
            y1[(size_t)j * n_s + n_s - 2u] = dp[m - 1u];
            for (int k = (int)m - 2; k >= 0; k--) {
                y1[(size_t)j * n_s + (uint32_t)k + 1u] =
                    dp[k] - cp[k] * y1[(size_t)j * n_s + (uint32_t)k + 2u];
            }
        }

        // Second v-sweep -> u_cur + Ikonen-Toivanen
        for (uint32_t i = 0u; i < n_s; i++) {
            if (i == 0u || i == n_s - 1u) {
                for (uint32_t j = 0u; j < n_v; j++) {
                    u_cur[(size_t)j * n_s + i] = i == 0u ? b_lo : b_hi;
                }
                continue;
            }
            for (uint32_t j = 0u; j < n_v; j++) {
                size_t idx = (size_t)j * n_s + i;
                double al = -th * step_dt * va[j];
                double bl = 1.0 - th * step_dt * vb[j];
                double cl = -th * step_dt * vc[j];
                double a2u = vb[j] * u_cur[idx];
                if (j > 0u) a2u += va[j] * u_cur[idx - n_s];
                if (j + 1u < n_v) a2u += vc[j] * u_cur[idx + n_s];
                double rhs = y1[idx] - th * step_dt * a2u;
                if (j == 0u) {
                    cp[0] = cl / bl;
                    dp[0] = rhs / bl;
                } else {
                    double denom = bl - al * cp[j - 1u];
                    cp[j] = (j + 1u < n_v) ? (cl / denom) : 0.0;
                    dp[j] = (rhs - al * dp[j - 1u]) / denom;
                }
            }
            double v_next = dp[n_v - 1u];
            u_cur[(size_t)(n_v - 1u) * n_s + i] = v_next;
            for (int j = (int)n_v - 2; j >= 0; j--) {
                v_next = dp[j] - cp[j] * v_next;
                u_cur[(size_t)j * n_s + i] = v_next;
            }
            if (ex == BM_FIN_AMERICAN) {
                double p_i = pay[i];
                for (uint32_t j = 0u; j < n_v; j++) {
                    size_t idx = (size_t)j * n_s + i;
                    double u_tilde = u_cur[idx];
                    double u_proj = fmax(u_tilde - step_dt * lam[idx], p_i);
                    double l_new = fmax(lam[idx] + (p_i - u_tilde) / step_dt,
                                        0.0);
                    u_cur[idx] = u_proj;
                    lam[idx] = l_new;
                }
            }
        }
    }

    // Bilinear interpolation at (log(spot), v0)
    uint32_t ix = 0u;
    while (ix + 2u < n_s && xg[ix + 1u] < x_spot) {
        ix++;
    }
    uint32_t iv = 0u;
    while (iv + 2u < n_v && vg[iv + 1u] < v0) {
        iv++;
    }
    double tx = (x_spot - xg[ix]) / (xg[ix + 1u] - xg[ix]);
    double tv = (v0 - vg[iv]) / (vg[iv + 1u] - vg[iv]);
    double v00 = u_cur[(size_t)iv * n_s + ix];
    double v10 = u_cur[(size_t)iv * n_s + ix + 1u];
    double v01 = u_cur[(size_t)(iv + 1u) * n_s + ix];
    double v11 = u_cur[(size_t)(iv + 1u) * n_s + ix + 1u];
    double res = (1.0 - tx) * (1.0 - tv) * v00 + tx * (1.0 - tv) * v10 +
                 (1.0 - tx) * tv * v01 + tx * tv * v11;

    free(xg);
    free(vg);
    free(xd1l);
    free(xd1m);
    free(xd1r);
    free(xd2l);
    free(xd2m);
    free(xd2r);
    free(vd1l);
    free(vd1m);
    free(vd1r);
    free(va);
    free(vb);
    free(vc);
    free(u_cur);
    free(y0);
    free(y1);
    free(y2);
    free(lam);
    free(pay);
    free(a1a);
    free(a1b);
    free(a1c);
    free(cp);
    free(dp);
    return res;
}

static void ref_lsm_f64(const bm_fin_lsm_desc *desc, double out[4])
{
    const uint32_t n_paths = desc->n_paths;
    const uint32_t n_steps = desc->n_steps;
    const uint32_t stride =
        desc->exercise_stride == 0u ? 1u : desc->exercise_stride;
    const int anti = (desc->flags & BM_FIN_LSM_ANTITHETIC) != 0u;
    const double spot = (double)desc->spot;
    const double strike = (double)desc->strike;
    const double r = (double)desc->rate;
    const double q = (double)desc->div_yield;
    const double vol = (double)desc->vol;
    const double T = (double)desc->maturity;
    const double dt = T / (double)n_steps;
    const double drift = (r - q - 0.5 * vol * vol) * dt;
    const double diff = vol * sqrt(dt);
    const double df = exp(-r * dt);
    const uint32_t k0 = (uint32_t)(desc->seed & 0xFFFFFFFFull);
    const uint32_t k1 = (uint32_t)(desc->seed >> 32);
    const uint32_t half = anti ? (n_paths >> 1) : n_paths;

    double *S = (double *)malloc((size_t)n_steps * n_paths * sizeof(double));
    double *cf = (double *)malloc((size_t)n_paths * sizeof(double));
    uint32_t *ex_step = (uint32_t *)malloc((size_t)n_paths * sizeof(uint32_t));

    const uint32_t tag = anti ? 0x4C534D30u : 0x4C534D31u;
    for (uint32_t pair = 0u; pair < half; pair++) {
        double sp = spot;
        double sm = spot;
        for (uint32_t step = 0u; step < n_steps; step++) {
            uint32_t block = step >> 2;
            uint32_t sub = step & 3u;
            uint32_t u[4];
            double z[4];
            ref_philox4x32_10(pair, block, tag, 0u, k0, k1, u);
            ref_box_muller_4(u, z);
            double zv = z[sub];
            sp *= exp(drift + diff * zv);
            S[(size_t)step * n_paths + pair] = sp;
            if (anti) {
                sm *= exp(drift - diff * zv);
                S[(size_t)step * n_paths + half + pair] = sm;
            }
        }
    }

    for (uint32_t p = 0u; p < n_paths; p++) {
        double st = S[(size_t)(n_steps - 1u) * n_paths + p];
        double pay = desc->is_put ? (strike - st) : (st - strike);
        if (pay > 0.0) {
            cf[p] = pay;
            ex_step[p] = n_steps;
        } else {
            cf[p] = 0.0;
            ex_step[p] = 0u;
        }
    }

    for (int step = (int)n_steps - 2; step >= 0; step--) {
        for (uint32_t p = 0u; p < n_paths; p++) {
            cf[p] *= df;
        }
        uint32_t t_idx = (uint32_t)(step + 1);
        if ((t_idx % stride) != 0u) {
            continue;
        }
        double A[16] = {0.0};
        double B[4] = {0.0};
        uint32_t cnt = 0u;
        for (uint32_t p = 0u; p < n_paths; p++) {
            double st = S[(size_t)step * n_paths + p];
            double pay = desc->is_put ? (strike - st) : (st - strike);
            if (pay > 0.0) {
                double x = st / strike;
                if (x > 16.0) {
                    x = 16.0;
                }
                double phi[4];
                phi[0] = 1.0;
                phi[1] = 1.0 - x;
                phi[2] = 1.0 - 2.0 * x + 0.5 * x * x;
                phi[3] = 1.0 - 3.0 * x + 1.5 * x * x - (x * x * x) / 6.0;
                double y = cf[p];
                for (int r0 = 0; r0 < 4; r0++) {
                    B[r0] += phi[r0] * y;
                    for (int c0 = 0; c0 <= r0; c0++) {
                        A[r0 * 4 + c0] += phi[r0] * phi[c0];
                    }
                }
                cnt++;
            }
        }
        if (cnt < 4u) {
            continue;
        }
        double tr = A[0] + A[5] + A[10] + A[15];
        double reg = 1e-6 * (tr * 0.25) + 1e-10;
        double L[16] = {0.0};
        int ok = 1;
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j <= i; j++) {
                double s = A[i * 4 + j] + (i == j ? reg : 0.0);
                for (int k = 0; k < j; k++) {
                    s -= L[i * 4 + k] * L[j * 4 + k];
                }
                if (i == j) {
                    if (s <= 1e-30) {
                        ok = 0;
                        break;
                    }
                    L[i * 4 + j] = sqrt(s);
                } else {
                    L[i * 4 + j] = s / L[j * 4 + j];
                }
            }
            if (!ok) {
                break;
            }
        }
        if (!ok) {
            continue;
        }
        double yv[4], beta[4];
        for (int i = 0; i < 4; i++) {
            double s = B[i];
            for (int k = 0; k < i; k++) {
                s -= L[i * 4 + k] * yv[k];
            }
            yv[i] = s / L[i * 4 + i];
        }
        for (int i = 3; i >= 0; i--) {
            double s = yv[i];
            for (int k = i + 1; k < 4; k++) {
                s -= L[k * 4 + i] * beta[k];
            }
            beta[i] = s / L[i * 4 + i];
        }
        for (uint32_t p = 0u; p < n_paths; p++) {
            double st = S[(size_t)step * n_paths + p];
            double pay = desc->is_put ? (strike - st) : (st - strike);
            if (pay > 0.0) {
                double x = st / strike;
                if (x > 16.0) {
                    x = 16.0;
                }
                double cont =
                    beta[0] + beta[1] * (1.0 - x) +
                    beta[2] * (1.0 - 2.0 * x + 0.5 * x * x) +
                    beta[3] * (1.0 - 3.0 * x + 1.5 * x * x - (x * x * x) / 6.0);
                if (pay >= cont) {
                    cf[p] = pay;
                    ex_step[p] = t_idx;
                }
            }
        }
    }

    double sum = 0.0, ex_cnt = 0.0, ex_time = 0.0;
    for (uint32_t p = 0u; p < n_paths; p++) {
        cf[p] *= df;
        sum += cf[p];
        if (ex_step[p] > 0u) {
            ex_cnt += 1.0;
            ex_time += (double)ex_step[p] * dt;
        }
    }
    double mean = sum / (double)n_paths;
    double imm = desc->is_put ? (strike - spot) : (spot - strike);
    if (imm < 0.0) {
        imm = 0.0;
    }
    double se = 0.0;
    if (anti) {
        double var_p = 0.0;
        for (uint32_t pair = 0u; pair < half; pair++) {
            double avg = 0.5 * (cf[pair] + cf[half + pair]);
            double d = avg - mean;
            var_p += d * d;
        }
        se = sqrt(var_p / ((double)half * (double)(half - 1u)));
    } else {
        double var = 0.0;
        for (uint32_t p = 0u; p < n_paths; p++) {
            double d = cf[p] - mean;
            var += d * d;
        }
        se = sqrt(var / ((double)n_paths * (double)(n_paths - 1u)));
    }
    out[0] = mean > imm ? mean : imm;
    out[1] = se;
    out[2] = ex_cnt / (double)n_paths;
    out[3] = ex_cnt > 0.0 ? (ex_time / ex_cnt) : 0.0;
    free(S);
    free(cf);
    free(ex_step);
}

static int cmp_double_asc(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static void ref_var_f64(const bm_fin_var_desc *desc, const float *chol_l,
                        const float *mu, const float *delta, const float *gamma,
                        const bm_fin_var_option *options, double *pnl_out,
                        double summary_out[4])
{
    const uint32_t N = desc->n_scen;
    const uint32_t M = desc->n_assets;
    const uint32_t K = desc->n_options;
    const int anti = (desc->flags & BM_FIN_VAR_ANTITHETIC) != 0u;
    const uint32_t half = anti ? (N >> 1) : N;
    const uint32_t k0 = (uint32_t)(desc->seed & 0xFFFFFFFFull);
    const uint32_t k1 = (uint32_t)(desc->seed >> 32);

    double *pnl = (double *)malloc((size_t)N * sizeof(double));
    double *loss = (double *)malloc((size_t)N * sizeof(double));
    double g[BM_FIN_VAR_MAX_ASSETS];
    double r[BM_FIN_VAR_MAX_ASSETS];

    const uint32_t tag = anti ? 0x56415230u : 0x56415231u;
    for (uint32_t s = 0u; s < N; s++) {
        uint32_t base_s = (anti && s >= half) ? (s - half) : s;
        double sign = (anti && s >= half) ? -1.0 : 1.0;
        for (uint32_t b = 0u; b * 4u < M; b++) {
            uint32_t u[4];
            double z4[4];
            ref_philox4x32_10(base_s, b, tag, 0u, k0, k1, u);
            ref_box_muller_4(u, z4);
            for (uint32_t j = 0u; j < 4u && b * 4u + j < M; j++) {
                g[b * 4u + j] = sign * z4[j];
            }
        }
        double acc = 0.0;
        for (uint32_t i = 0u; i < M; i++) {
            double zi = 0.0;
            for (uint32_t j = 0u; j <= i; j++) {
                zi += (double)chol_l[(size_t)i * M + j] * g[j];
            }
            double ri = (mu ? (double)mu[i] : 0.0) + zi;
            r[i] = ri;
            acc += (double)delta[i] * ri;
            if (gamma) {
                acc += 0.5 * (double)gamma[i] * ri * ri;
            }
        }
        for (uint32_t k = 0u; k < K; k++) {
            const bm_fin_var_option *o = &options[k];
            double r_a = r[o->asset_idx];
            if (r_a < -20.0) {
                r_a = -20.0;
            }
            if (r_a > 20.0) {
                r_a = 20.0;
            }
            double s_new = (double)o->spot * exp(r_a);
            double p_new =
                ref_bsm_f64(s_new, (double)o->strike, (double)o->rate,
                            (double)o->div_yield, (double)o->vol,
                            (double)o->maturity, (int)o->is_put)
                    .price;
            acc += (double)o->position * (p_new - (double)o->base_price);
        }
        pnl[s] = acc;
        loss[s] = -acc;
        if (pnl_out) {
            pnl_out[s] = acc;
        }
    }

    qsort(loss, (size_t)N, sizeof(double), cmp_double_asc);
    uint32_t k_var = (uint32_t)floor((double)desc->alpha * (double)(N - 1u));
    if (k_var >= N) {
        k_var = N - 1u;
    }
    double var_v = loss[k_var];
    double cvar_sum = 0.0;
    for (uint32_t j = k_var; j < N; j++) {
        cvar_sum += loss[j];
    }
    double cvar_v = cvar_sum / (double)(N - k_var);
    double mean = 0.0;
    for (uint32_t s = 0u; s < N; s++) {
        mean += pnl[s];
    }
    mean /= (double)N;
    double var_p = 0.0;
    for (uint32_t s = 0u; s < N; s++) {
        double d = pnl[s] - mean;
        var_p += d * d;
    }
    summary_out[0] = var_v;
    summary_out[1] = cvar_v >= var_v ? cvar_v : var_v;
    summary_out[2] = mean;
    summary_out[3] = sqrt(var_p / (double)(N - 1u));

    free(pnl);
    free(loss);
}

// ---------------------------------------------------------------------------
// 1. Validation, Bounds, Overlap, Overflow & Extreme Float Ratio Tests (CPU)
// ---------------------------------------------------------------------------

static void test_validation_cpu(void)
{
    bm_fin_params bad_p = {.threads = BM_FIN_MAX_THREADS + 1u, .flags = 0u};
    CHECK(bm_fin_params_check(&bad_p) == BM_ERR_RANGE, "threads > max");
    bm_fin_params bad_pf = {.threads = 0u, .flags = 1u};
    CHECK(bm_fin_params_check(&bad_pf) == BM_ERR_ARG, "bad params flags");
    CHECK(bm_fin_params_check(NULL) == BM_OK, "NULL params ok");

    bm_fin_bsm_desc bd = {.n = 0u, .flags = 0u};
    CHECK(bm_fin_bsm_desc_check(&bd) == BM_ERR_ARG, "bsm n=0");
    bd.n = 4u;
    bd.flags = 1u;
    CHECK(bm_fin_bsm_desc_check(&bd) == BM_ERR_ARG, "bsm flags");
    CHECK(bm_fin_bsm_out_bytes(0u) == 0u, "bsm out bytes 0");
    CHECK(bm_fin_bsm_out_bytes(100u) == 2400u, "bsm out bytes 100");
    CHECK(bm_fin_var_chol_bytes(64u) == 64u * 64u * 4u, "chol bytes");

    bm_fin_iv_desc ivd = {.n = 4u, .max_iters = 200u};
    CHECK(bm_fin_iv_desc_check(&ivd) == BM_ERR_RANGE, "iv max_iters");
    ivd.max_iters = 32u;
    ivd.tol = 0.5f;
    CHECK(bm_fin_iv_desc_check(&ivd) == BM_ERR_RANGE, "iv tol");
    ivd.tol = 1e-6f;
    ivd.vol_min = 5.0f;
    ivd.vol_max = 1.0f;
    CHECK(bm_fin_iv_desc_check(&ivd) == BM_ERR_RANGE, "iv vol bounds");

    bm_fin_pde1d_desc pd = {.batch = 1u, .n_s = 8u, .n_t = 10u, .flags = 0u};
    CHECK(bm_fin_pde1d_desc_check(&pd) == BM_ERR_RANGE, "pde1d n_s < 16");
    pd.n_s = 64u;
    pd.n_t = 1u;
    CHECK(bm_fin_pde1d_desc_check(&pd) == BM_ERR_RANGE, "pde1d n_t < 2");

    // Extreme float32 ratio guards -> BM_ERR_RANGE
    bm_fin_pde1d_contract pc = {
        .spot = 1e20f,
        .strike = 1e-20f,
        .rate = 0.05f,
        .div_yield = 0.0f,
        .vol = 0.2f,
        .maturity = 1.0f,
        .barrier = 0.0f,
        .s_min = 0.0f,
        .s_max = 0.0f,
        .is_put = 0u,
        .exercise = BM_FIN_EUROPEAN,
        .barrier_type = BM_FIN_BARRIER_NONE,
    };
    CHECK(bm_fin_pde1d_contract_check(&pc, 64u, 32u) == BM_ERR_RANGE,
          "pde1d extreme spot/strike ratio");
    pc.spot = 100.0f;
    pc.strike = 100.0f;
    pc.vol = 50.0f;
    CHECK(bm_fin_pde1d_contract_check(&pc, 64u, 32u) == BM_ERR_RANGE,
          "pde1d extreme vol");
    pc.vol = NAN;
    CHECK(bm_fin_pde1d_contract_check(&pc, 64u, 32u) == BM_ERR_NONFINITE,
          "pde1d NaN vol");

    bm_fin_heston_desc hd = {
        .batch = 1u, .n_s = 32u, .n_v = 16u, .n_t = 10u, .theta = 0.3f};
    CHECK(bm_fin_heston_desc_check(&hd) == BM_ERR_RANGE, "heston theta < 0.5");
    hd.theta = 0.5f;
    bm_fin_heston_contract hc = {
        .spot = 100.0f,
        .strike = 100.0f,
        .rate = 0.05f,
        .div_yield = 0.0f,
        .v0 = 0.04f,
        .kappa = 2.0f,
        .eta = 0.04f,
        .sigma_v = 0.3f,
        .rho = -1.0f,
        .maturity = 1.0f,
    };
    CHECK(bm_fin_heston_contract_check(&hc, &hd) == BM_ERR_RANGE,
          "heston |rho| >= 1");
    hc.rho = -0.7f;
    hc.spot = 1e20f;
    hc.strike = 1e-20f;
    CHECK(bm_fin_heston_contract_check(&hc, &hd) == BM_ERR_RANGE,
          "heston extreme ratio");

    bm_fin_lsm_desc ld = {
        .n_paths = 33u,
        .n_steps = 10u,
        .is_put = 1u,
        .spot = 100.0f,
        .strike = 100.0f,
        .rate = 0.05f,
        .vol = 0.2f,
        .maturity = 1.0f,
        .flags = BM_FIN_LSM_ANTITHETIC,
    };
    CHECK(bm_fin_lsm_desc_check(&ld) == BM_ERR_ARG,
          "lsm odd paths antithetic");
    ld.n_paths = 64u;
    ld.spot = 1e15f;
    ld.strike = 1e-15f;
    CHECK(bm_fin_lsm_desc_check(&ld) == BM_ERR_RANGE, "lsm extreme ratio");

    bm_fin_var_desc vd = {
        .n_scen = 64u,
        .n_assets = 4u,
        .n_options = 0u,
        .alpha = 0.5f,
        .seed = 1u,
    };
    CHECK(bm_fin_var_desc_check(&vd) == BM_ERR_RANGE, "var alpha <= 0.5");
    vd.alpha = 0.99f;
    vd.n_scen = 63u;
    vd.flags = BM_FIN_VAR_ANTITHETIC;
    CHECK(bm_fin_var_desc_check(&vd) == BM_ERR_ARG, "var odd antithetic");

    // Overlap checks on CPU
    float buf[64];
    for (int i = 0; i < 64; i++) {
        buf[i] = 100.0f;
    }
    bm_fin_bsm_desc bd4 = {.n = 4u, .flags = 0u};
    CHECK(bm_cpu_fin_bsm_greeks_f32(&bd4, buf, buf, buf, NULL, buf, buf, NULL,
                                    buf + 2, NULL) == BM_ERR_ARG,
          "bsm out-input overlap");
    bm_fin_iv_desc id4 = {.n = 4u};
    CHECK(bm_cpu_fin_implied_vol_f32(&id4, buf, buf, buf, buf, NULL, buf, NULL,
                                     buf, (uint8_t *)buf, NULL) == BM_ERR_ARG,
          "iv out-out overlap");
    bm_fin_pde1d_desc pd1 = {.batch = 2u, .n_s = 16u, .n_t = 4u, .flags = 0u};
    bm_fin_pde1d_contract pcs[2] = {
        {.spot = 100.0f,
         .strike = 100.0f,
         .rate = 0.05f,
         .vol = 0.2f,
         .maturity = 1.0f},
        {.spot = 100.0f,
         .strike = 100.0f,
         .rate = 0.05f,
         .vol = 0.2f,
         .maturity = 1.0f},
    };
    CHECK(bm_cpu_fin_pde_1d_f32(&pd1, pcs, buf, buf, NULL, NULL) == BM_ERR_ARG,
          "pde1d price-delta overlap");
}

// ---------------------------------------------------------------------------
// 2. CPU Pillar 1: BSM + 5 Greeks, Put-Call Parity, FD Greeks & Implied Vol
// ---------------------------------------------------------------------------

static void test_bsm_and_iv_cpu(void)
{
    uint64_t rng = 0x123456789ABCDEF0ull;
    const uint32_t n = 4099u; // odd prime-ish size for NEON tail
    float *spot = (float *)malloc(n * sizeof(float));
    float *strike = (float *)malloc(n * sizeof(float));
    float *rate = (float *)malloc(n * sizeof(float));
    float *div_y = (float *)malloc(n * sizeof(float));
    float *vol = (float *)malloc(n * sizeof(float));
    float *mat = (float *)malloc(n * sizeof(float));
    uint8_t *is_put = (uint8_t *)malloc(n);
    float *out = (float *)malloc(6u * n * sizeof(float));
    float *out_put = (float *)malloc(6u * n * sizeof(float));
    uint8_t *all_put = (uint8_t *)malloc(n);
    memset(all_put, 1, n);

    for (uint32_t i = 0u; i < n; i++) {
        spot[i] = rand_f32(&rng, 20.0f, 300.0f);
        float mny = rand_f32(&rng, 0.25f, 4.0f);
        strike[i] = spot[i] * mny;
        rate[i] = rand_f32(&rng, -0.02f, 0.12f);
        div_y[i] = rand_f32(&rng, 0.0f, 0.06f);
        vol[i] = rand_f32(&rng, 0.05f, 1.5f);
        mat[i] = rand_f32(&rng, 0.005f, 8.0f);
        is_put[i] = (uint8_t)(i & 1u);
    }
    // Inject invalid elements at end to verify NaN propagation
    spot[n - 3u] = -1.0f;
    vol[n - 2u] = 0.0f;
    mat[n - 1u] = NAN;

    bm_fin_bsm_desc bd = {.n = n, .flags = 0u};
    CHECK(bm_cpu_fin_bsm_greeks_f32(&bd, spot, strike, rate, div_y, vol, mat,
                                    is_put, out, NULL) == BM_OK,
          "cpu bsm ok");

    double l2_num[6] = {0}, l2_den[6] = {0};
    for (uint32_t i = 0u; i < n - 3u; i++) {
        ref_bsm_out ref =
            ref_bsm_f64(spot[i], strike[i], rate[i], div_y[i], vol[i], mat[i],
                        is_put[i]);
        double rv[6] = {ref.price, ref.delta, ref.gamma,
                        ref.vega,  ref.theta, ref.rho};
        for (int c = 0; c < 6; c++) {
            double got = (double)out[(size_t)c * n + i];
            double err = got - rv[c];
            l2_num[c] += err * err;
            l2_den[c] += rv[c] * rv[c];
        }
    }
    for (int c = 0; c < 6; c++) {
        double rel = sqrt(l2_num[c] / fmax(l2_den[c], 1e-30));
        CHECK(rel < 1e-5, "cpu bsm component %d rel_l2=%.3e", c, rel);
    }
    for (uint32_t i = n - 3u; i < n; i++) {
        for (int c = 0; c < 6; c++) {
            CHECK(isnan(out[(size_t)c * n + i]), "invalid elem NaN");
        }
    }

    // Put-Call Parity: C - P == S e^{-qT} - K e^{-rT} (also tests is_put==NULL)
    bm_fin_bsm_desc bd_valid = {.n = n - 3u, .flags = 0u};
    CHECK(bm_cpu_fin_bsm_greeks_f32(&bd_valid, spot, strike, rate, div_y, vol,
                                    mat, NULL, out, NULL) == BM_OK,
          "cpu bsm call-only");
    CHECK(bm_cpu_fin_bsm_greeks_f32(&bd_valid, spot, strike, rate, div_y, vol,
                                    mat, all_put, out_put, NULL) == BM_OK,
          "cpu bsm put-only");
    double max_pcp = 0.0;
    for (uint32_t i = 0u; i < n - 3u; i++) {
        double lhs = (double)out[i] - (double)out_put[i];
        double rhs = (double)spot[i] * exp(-(double)div_y[i] * (double)mat[i]) -
                     (double)strike[i] * exp(-(double)rate[i] * (double)mat[i]);
        double rel = fabs(lhs - rhs) / fmax((double)spot[i], 1.0);
        if (rel > max_pcp) {
            max_pcp = rel;
        }
    }
    CHECK(max_pcp < 1e-5, "put-call parity max_rel=%.3e", max_pcp);

    // Central finite-difference verification of all 5 Greeks
    {
        float s0 = 115.0f, k0 = 105.0f, r0 = 0.045f, q0 = 0.015f, v0 = 0.28f,
              t0 = 1.25f;
        uint8_t ip[2] = {0u, 1u};
        for (int p = 0; p < 2; p++) {
            float g6[6];
            bm_fin_bsm_desc d1 = {.n = 1u};
            CHECK(bm_cpu_fin_bsm_greeks_f32(&d1, &s0, &k0, &r0, &q0, &v0, &t0,
                                            &ip[p], g6, NULL) == BM_OK,
                  "fd single");
            double h_s = 1e-3, h_v = 1e-4, h_t = 1e-4, h_r = 1e-4;
            double v_sp = ref_bsm_f64(s0 + h_s, k0, r0, q0, v0, t0, p).price;
            double v_sm = ref_bsm_f64(s0 - h_s, k0, r0, q0, v0, t0, p).price;
            double v_0 = ref_bsm_f64(s0, k0, r0, q0, v0, t0, p).price;
            double fd_delta = (v_sp - v_sm) / (2.0 * h_s);
            double fd_gamma = (v_sp - 2.0 * v_0 + v_sm) / (h_s * h_s);
            double fd_vega =
                (ref_bsm_f64(s0, k0, r0, q0, v0 + h_v, t0, p).price -
                 ref_bsm_f64(s0, k0, r0, q0, v0 - h_v, t0, p).price) /
                (2.0 * h_v);
            double fd_theta =
                -(ref_bsm_f64(s0, k0, r0, q0, v0, t0 + h_t, p).price -
                  ref_bsm_f64(s0, k0, r0, q0, v0, t0 - h_t, p).price) /
                (2.0 * h_t);
            double fd_rho =
                (ref_bsm_f64(s0, k0, r0 + h_r, q0, v0, t0, p).price -
                 ref_bsm_f64(s0, k0, r0 - h_r, q0, v0, t0, p).price) /
                (2.0 * h_r);
            CHECK(fabs(g6[1] - fd_delta) < 1e-4, "fd delta p=%d", p);
            CHECK(fabs(g6[2] - fd_gamma) < 1e-4, "fd gamma p=%d", p);
            CHECK(fabs(g6[3] - fd_vega) < 1e-3, "fd vega p=%d", p);
            CHECK(fabs(g6[4] - fd_theta) < 1e-3, "fd theta p=%d", p);
            CHECK(fabs(g6[5] - fd_rho) < 1e-3, "fd rho p=%d", p);
        }
    }

    // Implied Volatility across extreme moneyness (0.2 <= K/S <= 5.0), deep
    // OTM/ITM, near-intrinsic, short/long maturities (1e-3..10), plus explicit
    // OUT_OF_BOUNDS and NON_FINITE status checks.
    const uint32_t m_iv = 2051u;
    float *iv_p = (float *)malloc(m_iv * sizeof(float));
    float *iv_s = (float *)malloc(m_iv * sizeof(float));
    float *iv_k = (float *)malloc(m_iv * sizeof(float));
    float *iv_r = (float *)malloc(m_iv * sizeof(float));
    float *iv_q = (float *)malloc(m_iv * sizeof(float));
    float *iv_t = (float *)malloc(m_iv * sizeof(float));
    float *iv_true = (float *)malloc(m_iv * sizeof(float));
    uint8_t *iv_put = (uint8_t *)malloc(m_iv);
    float *iv_out = (float *)malloc(m_iv * sizeof(float));
    uint8_t *iv_st = (uint8_t *)malloc(m_iv);

    for (uint32_t i = 0u; i < m_iv - 5u; i++) {
        iv_s[i] = rand_f32(&rng, 50.0f, 200.0f);
        double mny;
        if (i % 10u == 0u) {
            mny = (i % 20u == 0u) ? 0.2 : 5.0; // extreme 0.2 and 5.0 moneyness
            iv_t[i] = rand_f32(&rng, 1.0f, 10.0f);
        } else if (i % 7u == 0u) {
            mny = rand_f64(&rng, 0.85, 1.15);
            iv_t[i] = rand_f32(&rng, 1e-3f, 0.02f);
        } else {
            mny = rand_f64(&rng, 0.2, 5.0);
            iv_t[i] = rand_f32(&rng, 0.1f, 10.0f);
        }
        iv_k[i] = (float)(iv_s[i] * mny);
        iv_r[i] = rand_f32(&rng, -0.01f, 0.08f);
        iv_q[i] = rand_f32(&rng, 0.0f, 0.04f);
        iv_put[i] = (uint8_t)(i & 1u);
        double sig = rand_f64(&rng, 0.10, 2.5);
        double pr = ref_bsm_f64(iv_s[i], iv_k[i], iv_r[i], iv_q[i], sig,
                                iv_t[i], iv_put[i])
                        .price;
        // Keep prices with strictly representable float32 time value
        double df_q = exp(-(double)iv_q[i] * (double)iv_t[i]);
        double df_r = exp(-(double)iv_r[i] * (double)iv_t[i]);
        double intr = iv_put[i]
                          ? fmax((double)iv_k[i] * df_r - (double)iv_s[i] * df_q,
                                 0.0)
                          : fmax((double)iv_s[i] * df_q - (double)iv_k[i] * df_r,
                                 0.0);
        double upper = iv_put[i] ? ((double)iv_k[i] * df_r)
                                 : ((double)iv_s[i] * df_q);
        if (pr - intr < 1e-4 * (double)iv_s[i] ||
            upper - pr < 1e-4 * (double)iv_s[i]) {
            sig = fmin(fmax(fabs(log((double)iv_s[i] / (double)iv_k[i])) /
                                sqrt((double)iv_t[i]),
                            0.35),
                       4.0);
            pr = ref_bsm_f64(iv_s[i], iv_k[i], iv_r[i], iv_q[i], sig, iv_t[i],
                             iv_put[i])
                     .price;
        }
        iv_true[i] = (float)sig;
        iv_p[i] = (float)pr;
    }
    // 5 explicit status edge cases:
    // n-5: price below intrinsic -> OUT_OF_BOUNDS
    iv_s[m_iv - 5u] = 100.0f;
    iv_k[m_iv - 5u] = 80.0f;
    iv_r[m_iv - 5u] = 0.05f;
    iv_q[m_iv - 5u] = 0.0f;
    iv_t[m_iv - 5u] = 1.0f;
    iv_put[m_iv - 5u] = 0u;
    iv_p[m_iv - 5u] = 10.0f;
    // n-4: price above upper no-arbitrage bound -> OUT_OF_BOUNDS
    iv_s[m_iv - 4u] = 100.0f;
    iv_k[m_iv - 4u] = 100.0f;
    iv_r[m_iv - 4u] = 0.05f;
    iv_q[m_iv - 4u] = 0.0f;
    iv_t[m_iv - 4u] = 1.0f;
    iv_put[m_iv - 4u] = 0u;
    iv_p[m_iv - 4u] = 105.0f;
    // n-3: negative spot (finite out-of-domain) -> OUT_OF_BOUNDS
    iv_s[m_iv - 3u] = -10.0f;
    iv_k[m_iv - 3u] = 100.0f;
    iv_r[m_iv - 3u] = 0.05f;
    iv_q[m_iv - 3u] = 0.0f;
    iv_t[m_iv - 3u] = 1.0f;
    iv_put[m_iv - 3u] = 0u;
    iv_p[m_iv - 3u] = 5.0f;
    // n-2: NaN price -> NON_FINITE
    iv_s[m_iv - 2u] = 100.0f;
    iv_k[m_iv - 2u] = 100.0f;
    iv_r[m_iv - 2u] = 0.05f;
    iv_q[m_iv - 2u] = 0.0f;
    iv_t[m_iv - 2u] = 1.0f;
    iv_put[m_iv - 2u] = 0u;
    iv_p[m_iv - 2u] = NAN;
    // n-1: +Inf spot -> NON_FINITE
    iv_s[m_iv - 1u] = INFINITY;
    iv_k[m_iv - 1u] = 100.0f;
    iv_r[m_iv - 1u] = 0.05f;
    iv_q[m_iv - 1u] = 0.0f;
    iv_t[m_iv - 1u] = 1.0f;
    iv_put[m_iv - 1u] = 0u;
    iv_p[m_iv - 1u] = 5.0f;

    bm_fin_iv_desc ivd = {.n = m_iv, .max_iters = 32u, .tol = 1e-6f};
    CHECK(bm_cpu_fin_implied_vol_f32(&ivd, iv_p, iv_s, iv_k, iv_r, iv_q, iv_t,
                                     iv_put, iv_out, iv_st, NULL) == BM_OK,
          "cpu iv ok");
    uint32_t conv_cnt = 0u;
    double max_pr_err = 0.0;
    for (uint32_t i = 0u; i < m_iv - 5u; i++) {
        if (iv_st[i] == BM_FIN_IV_CONVERGED) {
            conv_cnt++;
            double p_back = ref_bsm_f64(iv_s[i], iv_k[i], iv_r[i], iv_q[i],
                                        iv_out[i], iv_t[i], iv_put[i])
                                .price;
            double perr = fabs(p_back - (double)iv_p[i]) / (double)iv_s[i];
            if (perr > max_pr_err) {
                max_pr_err = perr;
            }
        }
    }
    CHECK(conv_cnt == m_iv - 5u, "cpu iv converged=%u/%u", conv_cnt,
          m_iv - 5u);
    CHECK(max_pr_err < 1e-5, "cpu iv forward-inverse err=%.3e", max_pr_err);
    CHECK(iv_st[m_iv - 5u] == BM_FIN_IV_OUT_OF_BOUNDS, "iv below intr OOB");
    CHECK(iv_st[m_iv - 4u] == BM_FIN_IV_OUT_OF_BOUNDS, "iv above upper OOB");
    CHECK(iv_st[m_iv - 3u] == BM_FIN_IV_OUT_OF_BOUNDS, "iv neg spot OOB");
    CHECK(iv_st[m_iv - 2u] == BM_FIN_IV_NON_FINITE, "iv NaN price");
    CHECK(iv_st[m_iv - 1u] == BM_FIN_IV_NON_FINITE, "iv inf spot");

    free(spot);
    free(strike);
    free(rate);
    free(div_y);
    free(vol);
    free(mat);
    free(is_put);
    free(out);
    free(out_put);
    free(all_put);
    free(iv_p);
    free(iv_s);
    free(iv_k);
    free(iv_r);
    free(iv_q);
    free(iv_t);
    free(iv_true);
    free(iv_put);
    free(iv_out);
    free(iv_st);
}

// ---------------------------------------------------------------------------
// 3. CPU Pillar 2: 1D PDE (European BSM, Continuous Barrier, CRR American)
// ---------------------------------------------------------------------------

static void test_pde1d_cpu(void)
{
    bm_fin_pde1d_contract cs[8] = {
        // 0: European Call
        {.spot = 100.0f,
         .strike = 100.0f,
         .rate = 0.05f,
         .div_yield = 0.02f,
         .vol = 0.25f,
         .maturity = 1.0f,
         .is_put = 0u,
         .exercise = BM_FIN_EUROPEAN,
         .barrier_type = BM_FIN_BARRIER_NONE},
        // 1: European Put
        {.spot = 105.0f,
         .strike = 110.0f,
         .rate = 0.04f,
         .div_yield = 0.01f,
         .vol = 0.30f,
         .maturity = 0.75f,
         .is_put = 1u,
         .exercise = BM_FIN_EUROPEAN,
         .barrier_type = BM_FIN_BARRIER_NONE},
        // 2: American Put (classic early-exercise benchmark)
        {.spot = 100.0f,
         .strike = 100.0f,
         .rate = 0.06f,
         .div_yield = 0.0f,
         .vol = 0.25f,
         .maturity = 1.0f,
         .is_put = 1u,
         .exercise = BM_FIN_AMERICAN,
         .barrier_type = BM_FIN_BARRIER_NONE},
        // 3: American Call with dividend yield q > 0
        {.spot = 110.0f,
         .strike = 100.0f,
         .rate = 0.03f,
         .div_yield = 0.08f,
         .vol = 0.25f,
         .maturity = 1.0f,
         .is_put = 0u,
         .exercise = BM_FIN_AMERICAN,
         .barrier_type = BM_FIN_BARRIER_NONE},
        // 4: Down-and-Out European Call (H < K, H < S)
        {.spot = 105.0f,
         .strike = 100.0f,
         .rate = 0.05f,
         .div_yield = 0.01f,
         .vol = 0.25f,
         .maturity = 1.0f,
         .barrier = 85.0f,
         .is_put = 0u,
         .exercise = BM_FIN_EUROPEAN,
         .barrier_type = BM_FIN_BARRIER_DOWN_OUT},
        // 5: Up-and-Out European Put (H > K, H > S)
        {.spot = 95.0f,
         .strike = 100.0f,
         .rate = 0.05f,
         .div_yield = 0.02f,
         .vol = 0.25f,
         .maturity = 1.0f,
         .barrier = 115.0f,
         .is_put = 1u,
         .exercise = BM_FIN_EUROPEAN,
         .barrier_type = BM_FIN_BARRIER_UP_OUT},
        // 6: Already knocked-out Down-and-Out Call
        {.spot = 80.0f,
         .strike = 100.0f,
         .rate = 0.05f,
         .div_yield = 0.0f,
         .vol = 0.20f,
         .maturity = 1.0f,
         .barrier = 85.0f,
         .is_put = 0u,
         .exercise = BM_FIN_EUROPEAN,
         .barrier_type = BM_FIN_BARRIER_DOWN_OUT},
        // 7: American Down-and-Out Put
        {.spot = 100.0f,
         .strike = 105.0f,
         .rate = 0.06f,
         .div_yield = 0.0f,
         .vol = 0.25f,
         .maturity = 1.0f,
         .barrier = 80.0f,
         .is_put = 1u,
         .exercise = BM_FIN_AMERICAN,
         .barrier_type = BM_FIN_BARRIER_DOWN_OUT},
    };
    bm_fin_pde1d_desc pd = {.batch = 8u, .n_s = 512u, .n_t = 256u, .flags = 0u};
    float price[8], delta[8], gamma[8];
    CHECK(bm_cpu_fin_pde_1d_f32(&pd, cs, price, delta, gamma, NULL) == BM_OK,
          "cpu pde1d ok");

    for (uint32_t b = 0u; b < 8u; b++) {
        double rp, rd, rg;
        ref_pde1d_f64(&cs[b], pd.n_s, pd.n_t, &rp, &rd, &rg);
        CHECK(fabs((double)price[b] - rp) < 1e-3 * fmax(1.0, fabs(rp)),
              "pde1d[%u] vs double pde: got=%.6f ref=%.6f", b, price[b], rp);
        CHECK(fabs((double)delta[b] - rd) < 2e-3,
              "pde1d[%u] delta: got=%.6f ref=%.6f", b, delta[b], rd);
        CHECK(fabs((double)gamma[b] - rg) < 2e-3,
              "pde1d[%u] gamma: got=%.6f ref=%.6f", b, gamma[b], rg);
    }

    // Closed-form European BSM checks (contracts 0 & 1)
    for (uint32_t b = 0u; b < 2u; b++) {
        ref_bsm_out ex = ref_bsm_f64(cs[b].spot, cs[b].strike, cs[b].rate,
                                     cs[b].div_yield, cs[b].vol, cs[b].maturity,
                                     (int)cs[b].is_put);
        CHECK(fabs((double)price[b] - ex.price) < 2e-3 * ex.price,
              "pde1d[%u] vs exact BSM: got=%.6f exact=%.6f", b, price[b],
              ex.price);
        CHECK(fabs((double)delta[b] - ex.delta) < 5e-3,
              "pde1d[%u] delta vs exact BSM", b);
        CHECK(fabs((double)gamma[b] - ex.gamma) < 5e-3,
              "pde1d[%u] gamma vs exact BSM", b);
    }

    // Converged pure-double CRR Binomial Tree (N=2000) American checks (2 & 3)
    for (uint32_t b = 2u; b <= 3u; b++) {
        double crr = ref_crr_american_f64(
            cs[b].spot, cs[b].strike, cs[b].rate, cs[b].div_yield, cs[b].vol,
            cs[b].maturity, (int)cs[b].is_put, 2000u);
        double euro = ref_bsm_f64(cs[b].spot, cs[b].strike, cs[b].rate,
                                  cs[b].div_yield, cs[b].vol, cs[b].maturity,
                                  (int)cs[b].is_put)
                          .price;
        CHECK(price[b] > euro, "american[%u] strictly > european", b);
        CHECK(fabs((double)price[b] - crr) < 2e-3 * crr,
              "pde1d[%u] vs CRR(2000): got=%.6f crr=%.6f", b, price[b], crr);
    }

    // Exact closed-form continuous barrier checks (contracts 4, 5, 6)
    double doc =
        ref_down_out_call_f64(cs[4].spot, cs[4].strike, cs[4].barrier,
                              cs[4].rate, cs[4].div_yield, cs[4].vol,
                              cs[4].maturity);
    CHECK(fabs((double)price[4] - doc) < 3e-3 * doc,
          "down-out call: got=%.6f exact=%.6f", price[4], doc);
    double uop = ref_up_out_put_f64(cs[5].spot, cs[5].strike, cs[5].barrier,
                                    cs[5].rate, cs[5].div_yield, cs[5].vol,
                                    cs[5].maturity);
    CHECK(fabs((double)price[5] - uop) < 3e-3 * uop,
          "up-out put: got=%.6f exact=%.6f", price[5], uop);
    CHECK(price[6] == 0.0f && delta[6] == 0.0f && gamma[6] == 0.0f,
          "already knocked out == 0");
}

// ---------------------------------------------------------------------------
// 4. CPU Pillar 3: 2D Heston Craig-Sneyd ADI + Albrecher Fourier Proof
// ---------------------------------------------------------------------------

static void test_heston_cpu(void)
{
    bm_fin_heston_contract cs[5] = {
        // 0: Classic Heston European Call (negative rho, Feller satisfied)
        {.spot = 100.0f,
         .strike = 100.0f,
         .rate = 0.05f,
         .div_yield = 0.0f,
         .v0 = 0.04f,
         .kappa = 2.0f,
         .eta = 0.04f,
         .sigma_v = 0.30f,
         .rho = -0.70f,
         .maturity = 1.0f,
         .is_put = 0u,
         .exercise = BM_FIN_EUROPEAN},
        // 1: Heston European Put (negative rho, OTM/ITM skew)
        {.spot = 95.0f,
         .strike = 100.0f,
         .rate = 0.04f,
         .div_yield = 0.01f,
         .v0 = 0.06f,
         .kappa = 1.5f,
         .eta = 0.05f,
         .sigma_v = 0.35f,
         .rho = -0.60f,
         .maturity = 1.0f,
         .is_put = 1u,
         .exercise = BM_FIN_EUROPEAN},
        // 2: Positive correlation rho = +0.5, Feller violated (2*k*eta < sig^2)
        {.spot = 105.0f,
         .strike = 100.0f,
         .rate = 0.03f,
         .div_yield = 0.02f,
         .v0 = 0.04f,
         .kappa = 1.0f,
         .eta = 0.04f,
         .sigma_v = 0.50f,
         .rho = 0.50f,
         .maturity = 0.75f,
         .is_put = 0u,
         .exercise = BM_FIN_EUROPEAN},
        // 3: American Heston Put (Ikonen-Toivanen splitting)
        {.spot = 100.0f,
         .strike = 100.0f,
         .rate = 0.06f,
         .div_yield = 0.0f,
         .v0 = 0.04f,
         .kappa = 2.0f,
         .eta = 0.04f,
         .sigma_v = 0.30f,
         .rho = -0.70f,
         .maturity = 1.0f,
         .is_put = 1u,
         .exercise = BM_FIN_AMERICAN},
        // 4: European counterpart of #3 to check early-exercise premium
        {.spot = 100.0f,
         .strike = 100.0f,
         .rate = 0.06f,
         .div_yield = 0.0f,
         .v0 = 0.04f,
         .kappa = 2.0f,
         .eta = 0.04f,
         .sigma_v = 0.30f,
         .rho = -0.70f,
         .maturity = 1.0f,
         .is_put = 1u,
         .exercise = BM_FIN_EUROPEAN},
    };
    bm_fin_heston_desc hd = {
        .batch = 5u, .n_s = 128u, .n_v = 64u, .n_t = 120u, .theta = 0.5f};
    float price[5];
    CHECK(bm_cpu_fin_heston_adi_f32(&hd, cs, price, NULL) == BM_OK,
          "cpu heston adi ok");

    double l2_num = 0.0, l2_den = 0.0;
    for (uint32_t b = 0u; b < 5u; b++) {
        double ref = ref_heston_adi_f64(&cs[b], &hd);
        double err = (double)price[b] - ref;
        l2_num += err * err;
        l2_den += ref * ref;
        if (cs[b].exercise == BM_FIN_EUROPEAN) {
            double exact = ref_heston_fourier_f64(
                cs[b].spot, cs[b].strike, cs[b].rate, cs[b].div_yield, cs[b].v0,
                cs[b].kappa, cs[b].eta, cs[b].sigma_v, cs[b].rho,
                cs[b].maturity, (int)cs[b].is_put);
            double rel_ex = fabs((double)price[b] - exact) / fmax(exact, 1.0);
            CHECK(rel_ex < 1.5e-3,
                  "heston[%u] vs Albrecher Fourier: got=%.6f exact=%.6f "
                  "rel=%.3e",
                  b, price[b], exact, rel_ex);
        }
    }
    double rel_l2 = sqrt(l2_num / fmax(l2_den, 1e-30));
    CHECK(rel_l2 < 1e-4, "cpu heston vs double ADI rel_l2=%.3e", rel_l2);
    CHECK(price[3] > price[4],
          "American Heston put %.6f strictly > European %.6f", price[3],
          price[4]);
}

// ---------------------------------------------------------------------------
// 5. CPU Pillar 4: Longstaff-Schwartz American & Bermudan Monte Carlo
// ---------------------------------------------------------------------------

static void test_lsm_cpu(void)
{
    // Standard antithetic American Put vs pure-double LSM + CRR(2000)
    bm_fin_lsm_desc ld = {
        .n_paths = 32768u,
        .n_steps = 50u,
        .exercise_stride = 1u,
        .is_put = 1u,
        .spot = 36.0f,
        .strike = 40.0f,
        .rate = 0.06f,
        .div_yield = 0.0f,
        .vol = 0.20f,
        .maturity = 1.0f,
        .seed = 0x20260417ull,
        .flags = BM_FIN_LSM_ANTITHETIC,
    };
    float sum_cpu[4];
    CHECK(bm_cpu_fin_lsm_american_f32(&ld, sum_cpu, NULL) == BM_OK,
          "cpu lsm ok");
    double sum_ref[4];
    ref_lsm_f64(&ld, sum_ref);
    double num = 0.0, den = 0.0;
    for (int i = 0; i < 4; i++) {
        double d = (double)sum_cpu[i] - sum_ref[i];
        num += d * d;
        den += sum_ref[i] * sum_ref[i];
    }
    double rel = sqrt(num / fmax(den, 1e-30));
    CHECK(rel < 1e-3, "cpu lsm vs double rel_l2=%.3e (got=%.6f ref=%.6f)", rel,
          sum_cpu[0], sum_ref[0]);

    double crr = ref_crr_american_f64(ld.spot, ld.strike, ld.rate, ld.div_yield,
                                      ld.vol, ld.maturity, 1, 2000u);
    double euro = ref_bsm_f64(ld.spot, ld.strike, ld.rate, ld.div_yield, ld.vol,
                              ld.maturity, 1)
                      .price;
    CHECK(sum_cpu[0] > euro, "LSM American %.5f > European %.5f", sum_cpu[0],
          euro);
    CHECK(fabs((double)sum_cpu[0] - crr) < 0.015 * crr,
          "LSM vs CRR(2000): got=%.5f crr=%.5f se=%.5f", sum_cpu[0], crr,
          sum_cpu[1]);

    // Bermudan (exercise_stride = 5) & non-antithetic
    bm_fin_lsm_desc lb = ld;
    lb.n_paths = 8192u;
    lb.exercise_stride = 5u;
    lb.flags = 0u;
    float sum_b[4];
    double ref_b[4];
    CHECK(bm_cpu_fin_lsm_american_f32(&lb, sum_b, NULL) == BM_OK,
          "cpu lsm bermudan ok");
    ref_lsm_f64(&lb, ref_b);
    CHECK(fabs((double)sum_b[0] - ref_b[0]) < 1e-3 * fmax(1.0, ref_b[0]),
          "bermudan price got=%.5f ref=%.5f", sum_b[0], ref_b[0]);
    CHECK(sum_b[0] >= euro * 0.99, "bermudan >= euro");
}

// ---------------------------------------------------------------------------
// 6. CPU Pillar 5: Portfolio VaR / CVaR, Analytical Gaussian & Coherence
// ---------------------------------------------------------------------------

static void build_test_chol(uint32_t M, uint64_t *rng, float *L)
{
    memset(L, 0, (size_t)M * M * sizeof(float));
    for (uint32_t i = 0u; i < M; i++) {
        double row_sq = 0.0;
        for (uint32_t j = 0u; j < i; j++) {
            double v = rand_f64(rng, -0.05, 0.05) / sqrt((double)M);
            L[(size_t)i * M + j] = (float)v;
            row_sq += v * v;
        }
        double sig_i = rand_f64(rng, 0.015, 0.04);
        double diag = sqrt(fmax(sig_i * sig_i - row_sq, 1e-6));
        L[(size_t)i * M + i] = (float)diag;
    }
}

static void test_var_cpu(void)
{
    uint64_t rng = 0x55AA123499887766ull;

    // 1. Full revaluation: Delta + Gamma + mu + K BSM options vs pure-double
    const uint32_t N = 16384u;
    const uint32_t M = 32u;
    const uint32_t K = 16u;
    float *L = (float *)malloc((size_t)M * M * sizeof(float));
    float *mu = (float *)malloc(M * sizeof(float));
    float *delta = (float *)malloc(M * sizeof(float));
    float *gamma = (float *)malloc(M * sizeof(float));
    bm_fin_var_option *opts =
        (bm_fin_var_option *)malloc(K * sizeof(bm_fin_var_option));
    build_test_chol(M, &rng, L);
    for (uint32_t i = 0u; i < M; i++) {
        mu[i] = rand_f32(&rng, -0.001f, 0.002f);
        delta[i] = rand_f32(&rng, -500.0f, 800.0f);
        gamma[i] = rand_f32(&rng, -1000.0f, 1500.0f);
    }
    for (uint32_t k = 0u; k < K; k++) {
        opts[k].asset_idx = k % M;
        opts[k].is_put = k & 1u;
        opts[k].position = (k % 3u == 0u) ? -10.0f : 12.0f;
        opts[k].spot = 100.0f + (float)k * 2.0f;
        opts[k].strike = 98.0f + (float)k * 2.5f;
        opts[k].rate = 0.04f;
        opts[k].div_yield = 0.01f;
        opts[k].vol = 0.22f + 0.01f * (float)(k % 5u);
        opts[k].maturity = 0.5f + 0.1f * (float)(k % 4u);
        opts[k].base_price =
            (float)ref_bsm_f64(opts[k].spot, opts[k].strike, opts[k].rate,
                               opts[k].div_yield, opts[k].vol, opts[k].maturity,
                               (int)opts[k].is_put)
                .price;
    }

    bm_fin_var_desc vd = {
        .n_scen = N,
        .n_assets = M,
        .n_options = K,
        .alpha = 0.99f,
        .seed = 0xCAFEBABE1234ull,
        .flags = BM_FIN_VAR_ANTITHETIC,
    };
    float *pnl_cpu = (float *)malloc(N * sizeof(float));
    float sum_cpu[4];
    CHECK(bm_cpu_fin_portfolio_var_f32(&vd, L, mu, delta, gamma, opts, pnl_cpu,
                                       sum_cpu, NULL) == BM_OK,
          "cpu var full reval ok");

    double *pnl_ref = (double *)malloc(N * sizeof(double));
    double sum_ref[4];
    ref_var_f64(&vd, L, mu, delta, gamma, opts, pnl_ref, sum_ref);

    double p_num = 0.0, p_den = 0.0;
    for (uint32_t s = 0u; s < N; s++) {
        double d = (double)pnl_cpu[s] - pnl_ref[s];
        p_num += d * d;
        p_den += pnl_ref[s] * pnl_ref[s];
    }
    double p_rel = sqrt(p_num / fmax(p_den, 1e-30));
    CHECK(p_rel < 1e-4, "cpu var pnl rel_l2=%.3e", p_rel);
    double s_num = 0.0, s_den = 0.0;
    for (int i = 0; i < 4; i++) {
        double d = (double)sum_cpu[i] - sum_ref[i];
        s_num += d * d;
        s_den += sum_ref[i] * sum_ref[i];
    }
    double s_rel = sqrt(s_num / fmax(s_den, 1e-30));
    CHECK(s_rel < 1e-4, "cpu var summary rel_l2=%.3e", s_rel);
    CHECK(sum_cpu[1] >= sum_cpu[0], "CVaR %.6f >= VaR %.6f", sum_cpu[1],
          sum_cpu[0]);

    // pnl_out == NULL parity
    float sum_nopnl[4];
    CHECK(bm_cpu_fin_portfolio_var_f32(&vd, L, mu, delta, gamma, opts, NULL,
                                       sum_nopnl, NULL) == BM_OK,
          "cpu var pnl_out=NULL ok");
    for (int i = 0; i < 4; i++) {
        CHECK(fabsf(sum_nopnl[i] - sum_cpu[i]) <= 1e-5f * fmaxf(1.0f, fabsf(sum_cpu[i])),
              "pnl_out=NULL matches [%d]", i);
    }

    // 2. Exact analytical Gaussian linear-portfolio VaR/CVaR proof
    // PnL = delta^T L g ~ N(0, sigma_p^2), sigma_p = ||L^T delta||_2
    // alpha = 0.95 -> z_0.95 = 1.6448536269514722, phi(z)/(0.05) = 2.0627128075074257
    bm_fin_var_desc vg = {
        .n_scen = 131072u,
        .n_assets = M,
        .n_options = 0u,
        .alpha = 0.95f,
        .seed = 0x77777777ull,
        .flags = BM_FIN_VAR_ANTITHETIC,
    };
    float sum_g[4];
    CHECK(bm_cpu_fin_portfolio_var_f32(&vg, L, NULL, delta, NULL, NULL, NULL,
                                       sum_g, NULL) == BM_OK,
          "cpu gaussian var ok");
    double sigma_sq = 0.0;
    for (uint32_t j = 0u; j < M; j++) {
        double col = 0.0;
        for (uint32_t i = j; i < M; i++) {
            col += (double)L[(size_t)i * M + j] * (double)delta[i];
        }
        sigma_sq += col * col;
    }
    double sigma_p = sqrt(sigma_sq);
    double z_95 = 1.6448536269514722;
    double var_exact = z_95 * sigma_p;
    double cvar_exact = (norm_pdf_d(z_95) / 0.05) * sigma_p;
    CHECK(fabs((double)sum_g[0] - var_exact) < 0.015 * var_exact,
          "Gaussian VaR got=%.4f exact=%.4f", sum_g[0], var_exact);
    CHECK(fabs((double)sum_g[1] - cvar_exact) < 0.015 * cvar_exact,
          "Gaussian CVaR got=%.4f exact=%.4f", sum_g[1], cvar_exact);
    CHECK(fabs((double)sum_g[3] - sigma_p) < 0.01 * sigma_p,
          "Gaussian std got=%.4f exact=%.4f", sum_g[3], sigma_p);
    CHECK(sum_g[1] >= sum_g[0], "Gaussian CVaR >= VaR");

    // 3. Adversarial heavy-tie portfolio (all delta=0, gamma=0 -> all PnL == 0)
    float *z_delta = (float *)calloc(M, sizeof(float));
    bm_fin_var_desc vt = {
        .n_scen = 1024u, .n_assets = M, .n_options = 0u, .alpha = 0.99f};
    float sum_t[4];
    CHECK(bm_cpu_fin_portfolio_var_f32(&vt, L, NULL, z_delta, NULL, NULL, NULL,
                                       sum_t, NULL) == BM_OK,
          "tie portfolio ok");
    CHECK(fabsf(sum_t[0]) < 1e-7f && fabsf(sum_t[1]) < 1e-7f &&
              sum_t[1] >= sum_t[0],
          "all-zero tie coherence");

    free(L);
    free(mu);
    free(delta);
    free(gamma);
    free(opts);
    free(pnl_cpu);
    free(pnl_ref);
    free(z_delta);
}

// ---------------------------------------------------------------------------
// 7. 4-Thread CPU TSan Stress (All 6 CPU APIs Concurrently)
// ---------------------------------------------------------------------------

typedef struct cpu_tsan_arg {
    uint32_t tid;
    int err;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *arg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)arg;
    uint64_t rng = 0x9001ull + (uint64_t)a->tid * 1337ull;
    bm_fin_params p = {.threads = 2u, .flags = 0u};

    const uint32_t n = 513u;
    float *s = (float *)malloc(n * sizeof(float));
    float *k = (float *)malloc(n * sizeof(float));
    float *r = (float *)malloc(n * sizeof(float));
    float *v = (float *)malloc(n * sizeof(float));
    float *t = (float *)malloc(n * sizeof(float));
    float *out = (float *)malloc(6u * n * sizeof(float));
    float *iv = (float *)malloc(n * sizeof(float));
    for (uint32_t i = 0u; i < n; i++) {
        s[i] = 100.0f;
        k[i] = 90.0f + (float)(i % 25u);
        r[i] = 0.04f;
        v[i] = 0.25f;
        t[i] = 1.0f;
    }
    bm_fin_bsm_desc bd = {.n = n};
    if (bm_cpu_fin_bsm_greeks_f32(&bd, s, k, r, NULL, v, t, NULL, out, &p) !=
        BM_OK) {
        a->err = 1;
    }
    bm_fin_iv_desc ivd = {.n = n, .max_iters = 24u};
    if (bm_cpu_fin_implied_vol_f32(&ivd, out, s, k, r, NULL, t, NULL, iv, NULL,
                                   &p) != BM_OK) {
        a->err = 2;
    }
    bm_fin_pde1d_desc pd = {.batch = 4u, .n_s = 64u, .n_t = 32u};
    bm_fin_pde1d_contract pcs[4];
    float p_out[4];
    for (uint32_t b = 0u; b < 4u; b++) {
        memset(&pcs[b], 0, sizeof pcs[b]);
        pcs[b].spot = 100.0f;
        pcs[b].strike = 95.0f + 3.0f * (float)b;
        pcs[b].rate = 0.05f;
        pcs[b].vol = 0.25f;
        pcs[b].maturity = 1.0f;
        pcs[b].is_put = b & 1u;
        pcs[b].exercise = BM_FIN_AMERICAN;
    }
    if (bm_cpu_fin_pde_1d_f32(&pd, pcs, p_out, NULL, NULL, &p) != BM_OK) {
        a->err = 3;
    }
    bm_fin_heston_desc hd = {
        .batch = 2u, .n_s = 32u, .n_v = 16u, .n_t = 16u, .theta = 0.5f};
    bm_fin_heston_contract hcs[2];
    float h_out[2];
    for (uint32_t b = 0u; b < 2u; b++) {
        memset(&hcs[b], 0, sizeof hcs[b]);
        hcs[b].spot = 100.0f;
        hcs[b].strike = 100.0f;
        hcs[b].rate = 0.05f;
        hcs[b].v0 = 0.04f;
        hcs[b].kappa = 2.0f;
        hcs[b].eta = 0.04f;
        hcs[b].sigma_v = 0.3f;
        hcs[b].rho = -0.6f;
        hcs[b].maturity = 1.0f;
        hcs[b].is_put = b;
    }
    if (bm_cpu_fin_heston_adi_f32(&hd, hcs, h_out, &p) != BM_OK) {
        a->err = 4;
    }
    bm_fin_lsm_desc ld = {.n_paths = 512u,
                          .n_steps = 12u,
                          .is_put = 1u,
                          .spot = 100.0f,
                          .strike = 100.0f,
                          .rate = 0.05f,
                          .vol = 0.25f,
                          .maturity = 1.0f,
                          .seed = 42u + a->tid,
                          .flags = BM_FIN_LSM_ANTITHETIC};
    float lsm_out[4];
    if (bm_cpu_fin_lsm_american_f32(&ld, lsm_out, &p) != BM_OK) {
        a->err = 5;
    }
    const uint32_t M = 8u;
    float L[64], delta[8];
    build_test_chol(M, &rng, L);
    for (uint32_t i = 0u; i < M; i++) {
        delta[i] = 100.0f;
    }
    bm_fin_var_desc vd = {.n_scen = 512u,
                          .n_assets = M,
                          .alpha = 0.95f,
                          .seed = 99u + a->tid};
    float var_out[4];
    if (bm_cpu_fin_portfolio_var_f32(&vd, L, NULL, delta, NULL, NULL, NULL,
                                     var_out, &p) != BM_OK) {
        a->err = 6;
    }

    free(s);
    free(k);
    free(r);
    free(v);
    free(t);
    free(out);
    free(iv);
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].tid = i;
        args[i].err = 0;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]) == 0,
              "pthread_create cpu");
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].err == 0, "cpu tsan worker %u err=%d", i, args[i].err);
    }
}

// ---------------------------------------------------------------------------
// 8. Hardware GPU, Private-Buffer, Hetero, Canary-Encode & TSan Tests
// ---------------------------------------------------------------------------

static id<MTLBuffer> alloc_shared(id<MTLDevice> dev, size_t len)
{
    return [dev newBufferWithLength:len > 0u ? len : 64u
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> alloc_private_from(id<MTLDevice> dev,
                                        id<MTLCommandQueue> q,
                                        const void *src, size_t len)
{
    id<MTLBuffer> stg = [dev newBufferWithBytes:src
                                         length:len
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> prv = [dev newBufferWithLength:len
                                         options:MTLResourceStorageModePrivate];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:stg sourceOffset:0 toBuffer:prv destinationOffset:0
                  size:len];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return prv;
}

static void readback_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             id<MTLBuffer> prv, void *dst, size_t len)
{
    id<MTLBuffer> stg = [dev newBufferWithLength:len
                                         options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:prv sourceOffset:0 toBuffer:stg destinationOffset:0
                  size:len];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, stg.contents, len);
}

static void check_canaries(id<MTLBuffer> buf, size_t off, size_t doc_bytes,
                           size_t total_len, const char *label)
{
    const uint8_t *p = (const uint8_t *)buf.contents;
    int bad_pre = 0, bad_post = 0;
    for (size_t i = 0u; i < off; i++) {
        if (p[i] != 0xA5u) {
            bad_pre = 1;
            break;
        }
    }
    for (size_t i = off + doc_bytes; i < total_len; i++) {
        if (p[i] != 0xA5u) {
            bad_post = 1;
            break;
        }
    }
    CHECK(!bad_pre && !bad_post, "%s canary intact (off=%zu len=%zu)", label,
          off, doc_bytes);
}

static void test_gpu_all_pillars(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                 bm_gpu_fin *gpu_ctx)
{
    uint64_t rng = 0xDEADBEEF12345678ull;

    // --- 1A. GPU BSM + 5 Greeks ---
    {
        const uint32_t n = 4099u;
        id<MTLBuffer> b_s = alloc_shared(dev, n * 4u);
        id<MTLBuffer> b_k = alloc_shared(dev, n * 4u);
        id<MTLBuffer> b_r = alloc_shared(dev, n * 4u);
        id<MTLBuffer> b_q = alloc_shared(dev, n * 4u);
        id<MTLBuffer> b_v = alloc_shared(dev, n * 4u);
        id<MTLBuffer> b_t = alloc_shared(dev, n * 4u);
        id<MTLBuffer> b_ip = alloc_shared(dev, n);
        id<MTLBuffer> b_out = alloc_shared(dev, 6u * n * 4u);
        float *s = (float *)b_s.contents;
        float *k = (float *)b_k.contents;
        float *r = (float *)b_r.contents;
        float *qv = (float *)b_q.contents;
        float *v = (float *)b_v.contents;
        float *t = (float *)b_t.contents;
        uint8_t *ip = (uint8_t *)b_ip.contents;
        for (uint32_t i = 0u; i < n; i++) {
            s[i] = rand_f32(&rng, 30.0f, 250.0f);
            k[i] = s[i] * rand_f32(&rng, 0.3f, 3.0f);
            r[i] = rand_f32(&rng, -0.01f, 0.09f);
            qv[i] = rand_f32(&rng, 0.0f, 0.05f);
            v[i] = rand_f32(&rng, 0.06f, 1.2f);
            t[i] = rand_f32(&rng, 0.01f, 5.0f);
            ip[i] = (uint8_t)(i & 1u);
        }
        s[n - 1u] = -5.0f;
        bm_fin_bsm_desc bd = {.n = n};
        bm_fin_info info = {0};
        CHECK(bm_gpu_fin_bsm_greeks_f32(
                  gpu_ctx, &bd, (__bridge void *)b_s, (__bridge void *)b_k,
                  (__bridge void *)b_r, (__bridge void *)b_q,
                  (__bridge void *)b_v, (__bridge void *)b_t,
                  (__bridge void *)b_ip, (__bridge void *)b_out, NULL,
                  &info) == BM_OK,
              "gpu bsm ok");
        CHECK(info.bytes_out == (uint64_t)n * 24u, "gpu bsm bytes_out");
        const float *out = (const float *)b_out.contents;
        double num[6] = {0}, den[6] = {0};
        for (uint32_t i = 0u; i < n - 1u; i++) {
            ref_bsm_out ref = ref_bsm_f64(s[i], k[i], r[i], qv[i], v[i], t[i],
                                          ip[i]);
            double rv[6] = {ref.price, ref.delta, ref.gamma,
                            ref.vega,  ref.theta, ref.rho};
            for (int c = 0; c < 6; c++) {
                double d = (double)out[(size_t)c * n + i] - rv[c];
                num[c] += d * d;
                den[c] += rv[c] * rv[c];
            }
        }
        for (int c = 0; c < 6; c++) {
            double rel = sqrt(num[c] / fmax(den[c], 1e-30));
            CHECK(rel < 1e-5, "gpu bsm comp %d rel_l2=%.3e", c, rel);
        }
        CHECK(isnan(out[n - 1u]), "gpu bsm invalid NaN");
    }

    // --- 1B. GPU Implied Vol + CPU==GPU status parity ---
    {
        const uint32_t n = 1031u;
        id<MTLBuffer> b_p = alloc_shared(dev, n * 4u);
        id<MTLBuffer> b_s = alloc_shared(dev, n * 4u);
        id<MTLBuffer> b_k = alloc_shared(dev, n * 4u);
        id<MTLBuffer> b_r = alloc_shared(dev, n * 4u);
        id<MTLBuffer> b_q = alloc_shared(dev, n * 4u);
        id<MTLBuffer> b_t = alloc_shared(dev, n * 4u);
        id<MTLBuffer> b_ip = alloc_shared(dev, n);
        id<MTLBuffer> b_iv = alloc_shared(dev, n * 4u);
        id<MTLBuffer> b_st = alloc_shared(dev, n);
        float *p = (float *)b_p.contents;
        float *s = (float *)b_s.contents;
        float *k = (float *)b_k.contents;
        float *r = (float *)b_r.contents;
        float *qv = (float *)b_q.contents;
        float *t = (float *)b_t.contents;
        uint8_t *ip = (uint8_t *)b_ip.contents;
        for (uint32_t i = 0u; i < n - 3u; i++) {
            s[i] = rand_f32(&rng, 50.0f, 200.0f);
            k[i] = s[i] * rand_f32(&rng, 0.3f, 3.0f);
            r[i] = rand_f32(&rng, 0.0f, 0.07f);
            qv[i] = rand_f32(&rng, 0.0f, 0.03f);
            t[i] = rand_f32(&rng, 0.02f, 4.0f);
            ip[i] = (uint8_t)(i & 1u);
            double sig = rand_f64(&rng, 0.15, 1.5);
            p[i] = (float)ref_bsm_f64(s[i], k[i], r[i], qv[i], sig, t[i], ip[i])
                       .price;
        }
        // 3 status cases: OOB low, OOB high, NaN
        s[n - 3u] = 100.0f;
        k[n - 3u] = 80.0f;
        r[n - 3u] = 0.05f;
        qv[n - 3u] = 0.0f;
        t[n - 3u] = 1.0f;
        ip[n - 3u] = 0u;
        p[n - 3u] = 5.0f;
        s[n - 2u] = 100.0f;
        k[n - 2u] = 100.0f;
        r[n - 2u] = 0.05f;
        qv[n - 2u] = 0.0f;
        t[n - 2u] = 1.0f;
        ip[n - 2u] = 0u;
        p[n - 2u] = 120.0f;
        s[n - 1u] = 100.0f;
        k[n - 1u] = 100.0f;
        r[n - 1u] = 0.05f;
        qv[n - 1u] = 0.0f;
        t[n - 1u] = 1.0f;
        ip[n - 1u] = 0u;
        p[n - 1u] = NAN;

        bm_fin_iv_desc ivd = {.n = n, .max_iters = 32u, .tol = 1e-6f};
        CHECK(bm_gpu_fin_implied_vol_f32(
                  gpu_ctx, &ivd, (__bridge void *)b_p, (__bridge void *)b_s,
                  (__bridge void *)b_k, (__bridge void *)b_r,
                  (__bridge void *)b_q, (__bridge void *)b_t,
                  (__bridge void *)b_ip, (__bridge void *)b_iv,
                  (__bridge void *)b_st, NULL, NULL) == BM_OK,
              "gpu iv ok");
        float *iv_cpu = (float *)malloc(n * 4u);
        uint8_t *st_cpu = (uint8_t *)malloc(n);
        CHECK(bm_cpu_fin_implied_vol_f32(&ivd, p, s, k, r, qv, t, ip, iv_cpu,
                                         st_cpu, NULL) == BM_OK,
              "cpu iv parity ok");
        const float *iv_gpu = (const float *)b_iv.contents;
        const uint8_t *st_gpu = (const uint8_t *)b_st.contents;
        double max_perr = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            CHECK(st_gpu[i] == st_cpu[i], "iv status mismatch at %u (%u vs %u)",
                  i, st_gpu[i], st_cpu[i]);
            if (st_gpu[i] == BM_FIN_IV_CONVERGED) {
                double pb = ref_bsm_f64(s[i], k[i], r[i], qv[i], iv_gpu[i],
                                        t[i], ip[i])
                                .price;
                double pe = fabs(pb - (double)p[i]) / (double)s[i];
                if (pe > max_perr) {
                    max_perr = pe;
                }
            }
        }
        CHECK(max_perr < 1e-5, "gpu iv forward-inverse err=%.3e", max_perr);
        free(iv_cpu);
        free(st_cpu);
    }

    // --- 2. GPU 1D PDE: small n_s=32, simdgroup n_s=256, general n_s=1200 ---
    {
        uint32_t tiers[3] = {32u, 256u, 1200u};
        uint32_t nts[3] = {40u, 150u, 80u};
        bm_fin_pde1d_contract cs[6] = {
            {.spot = 100.0f,
             .strike = 100.0f,
             .rate = 0.05f,
             .div_yield = 0.01f,
             .vol = 0.25f,
             .maturity = 1.0f,
             .is_put = 0u,
             .exercise = BM_FIN_EUROPEAN},
            {.spot = 100.0f,
             .strike = 100.0f,
             .rate = 0.06f,
             .div_yield = 0.0f,
             .vol = 0.25f,
             .maturity = 1.0f,
             .is_put = 1u,
             .exercise = BM_FIN_AMERICAN},
            {.spot = 110.0f,
             .strike = 100.0f,
             .rate = 0.03f,
             .div_yield = 0.08f,
             .vol = 0.25f,
             .maturity = 1.0f,
             .is_put = 0u,
             .exercise = BM_FIN_AMERICAN},
            {.spot = 105.0f,
             .strike = 100.0f,
             .rate = 0.05f,
             .div_yield = 0.01f,
             .vol = 0.25f,
             .maturity = 1.0f,
             .barrier = 85.0f,
             .is_put = 0u,
             .exercise = BM_FIN_EUROPEAN,
             .barrier_type = BM_FIN_BARRIER_DOWN_OUT},
            {.spot = 95.0f,
             .strike = 100.0f,
             .rate = 0.05f,
             .div_yield = 0.02f,
             .vol = 0.25f,
             .maturity = 1.0f,
             .barrier = 115.0f,
             .is_put = 1u,
             .exercise = BM_FIN_EUROPEAN,
             .barrier_type = BM_FIN_BARRIER_UP_OUT},
            {.spot = 80.0f,
             .strike = 100.0f,
             .rate = 0.05f,
             .vol = 0.25f,
             .maturity = 1.0f,
             .barrier = 85.0f,
             .is_put = 0u,
             .exercise = BM_FIN_EUROPEAN,
             .barrier_type = BM_FIN_BARRIER_DOWN_OUT},
        };
        id<MTLBuffer> b_c = alloc_shared(dev, sizeof cs);
        memcpy(b_c.contents, cs, sizeof cs);
        id<MTLBuffer> b_p = alloc_shared(dev, 6u * 4u);
        id<MTLBuffer> b_d = alloc_shared(dev, 6u * 4u);
        id<MTLBuffer> b_g = alloc_shared(dev, 6u * 4u);

        for (int ti = 0; ti < 3; ti++) {
            bm_fin_pde1d_desc pd = {
                .batch = 6u, .n_s = tiers[ti], .n_t = nts[ti]};
            CHECK(bm_gpu_fin_pde_1d_f32(gpu_ctx, &pd, (__bridge void *)b_c,
                                        (__bridge void *)b_p,
                                        (__bridge void *)b_d,
                                        (__bridge void *)b_g, NULL,
                                        NULL) == BM_OK,
                  "gpu pde1d tier n_s=%u ok", tiers[ti]);
            const float *gp = (const float *)b_p.contents;
            const float *gd = (const float *)b_d.contents;
            const float *gg = (const float *)b_g.contents;
            for (uint32_t b = 0u; b < 6u; b++) {
                double rp, rd, rg;
                ref_pde1d_f64(&cs[b], pd.n_s, pd.n_t, &rp, &rd, &rg);
                CHECK(fabs((double)gp[b] - rp) < 2e-3 * fmax(1.0, fabs(rp)),
                      "gpu pde1d n_s=%u b=%u: got=%.6f ref=%.6f", tiers[ti], b,
                      gp[b], rp);
                CHECK(fabs((double)gd[b] - rd) < 3e-3,
                      "gpu pde1d delta n_s=%u b=%u", tiers[ti], b);
                CHECK(fabs((double)gg[b] - rg) < 3e-3,
                      "gpu pde1d gamma n_s=%u b=%u", tiers[ti], b);
            }
        }
    }

    // --- 3. GPU 2D Heston ADI ---
    {
        bm_fin_heston_contract cs[4] = {
            {.spot = 100.0f,
             .strike = 100.0f,
             .rate = 0.05f,
             .div_yield = 0.0f,
             .v0 = 0.04f,
             .kappa = 2.0f,
             .eta = 0.04f,
             .sigma_v = 0.30f,
             .rho = -0.70f,
             .maturity = 1.0f,
             .is_put = 0u,
             .exercise = BM_FIN_EUROPEAN},
            {.spot = 95.0f,
             .strike = 100.0f,
             .rate = 0.04f,
             .div_yield = 0.01f,
             .v0 = 0.06f,
             .kappa = 1.5f,
             .eta = 0.05f,
             .sigma_v = 0.35f,
             .rho = -0.60f,
             .maturity = 1.0f,
             .is_put = 1u,
             .exercise = BM_FIN_EUROPEAN},
            {.spot = 105.0f,
             .strike = 100.0f,
             .rate = 0.03f,
             .div_yield = 0.02f,
             .v0 = 0.04f,
             .kappa = 1.0f,
             .eta = 0.04f,
             .sigma_v = 0.50f,
             .rho = 0.50f,
             .maturity = 0.75f,
             .is_put = 0u,
             .exercise = BM_FIN_EUROPEAN},
            {.spot = 100.0f,
             .strike = 100.0f,
             .rate = 0.06f,
             .div_yield = 0.0f,
             .v0 = 0.04f,
             .kappa = 2.0f,
             .eta = 0.04f,
             .sigma_v = 0.30f,
             .rho = -0.70f,
             .maturity = 1.0f,
             .is_put = 1u,
             .exercise = BM_FIN_AMERICAN},
        };
        id<MTLBuffer> b_c = alloc_shared(dev, sizeof cs);
        memcpy(b_c.contents, cs, sizeof cs);
        id<MTLBuffer> b_p = alloc_shared(dev, 4u * 4u);
        bm_fin_heston_desc hd = {
            .batch = 4u, .n_s = 128u, .n_v = 64u, .n_t = 100u, .theta = 0.5f};
        CHECK(bm_gpu_fin_heston_adi_f32(gpu_ctx, &hd, (__bridge void *)b_c,
                                        (__bridge void *)b_p, NULL,
                                        NULL) == BM_OK,
              "gpu heston adi ok");
        const float *gp = (const float *)b_p.contents;
        double num = 0.0, den = 0.0;
        for (uint32_t b = 0u; b < 4u; b++) {
            double ref = ref_heston_adi_f64(&cs[b], &hd);
            double d = (double)gp[b] - ref;
            num += d * d;
            den += ref * ref;
            if (cs[b].exercise == BM_FIN_EUROPEAN) {
                double ex = ref_heston_fourier_f64(
                    cs[b].spot, cs[b].strike, cs[b].rate, cs[b].div_yield,
                    cs[b].v0, cs[b].kappa, cs[b].eta, cs[b].sigma_v, cs[b].rho,
                    cs[b].maturity, (int)cs[b].is_put);
                CHECK(fabs((double)gp[b] - ex) / fmax(ex, 1.0) < 1.5e-3,
                      "gpu heston[%u] vs Fourier: got=%.6f exact=%.6f", b,
                      gp[b], ex);
            }
        }
        double rel = sqrt(num / fmax(den, 1e-30));
        CHECK(rel < 1e-4, "gpu heston vs double ADI rel_l2=%.3e", rel);
    }

    // --- 4. GPU Longstaff-Schwartz LSM ---
    {
        bm_fin_lsm_desc ld = {
            .n_paths = 32768u,
            .n_steps = 50u,
            .exercise_stride = 1u,
            .is_put = 1u,
            .spot = 36.0f,
            .strike = 40.0f,
            .rate = 0.06f,
            .div_yield = 0.0f,
            .vol = 0.20f,
            .maturity = 1.0f,
            .seed = 0x20260417ull,
            .flags = BM_FIN_LSM_ANTITHETIC,
        };
        id<MTLBuffer> b_sum = alloc_shared(dev, 16u);
        CHECK(bm_gpu_fin_lsm_american_f32(gpu_ctx, &ld, (__bridge void *)b_sum,
                                          NULL, NULL) == BM_OK,
              "gpu lsm ok");
        double ref[4];
        ref_lsm_f64(&ld, ref);
        const float *gs = (const float *)b_sum.contents;
        double num = 0.0, den = 0.0;
        for (int i = 0; i < 4; i++) {
            double d = (double)gs[i] - ref[i];
            num += d * d;
            den += ref[i] * ref[i];
        }
        double rel = sqrt(num / fmax(den, 1e-30));
        CHECK(rel < 1e-3, "gpu lsm vs double rel_l2=%.3e (got=%.6f ref=%.6f)",
              rel, gs[0], ref[0]);
    }

    // --- 5. GPU Portfolio VaR: MMA128 (M=64) AND MMA256 (M=160) ---
    {
        uint32_t m_list[2] = {64u, 160u};
        for (int mi = 0; mi < 2; mi++) {
            const uint32_t N = 16384u;
            const uint32_t M = m_list[mi];
            const uint32_t K = 12u;
            id<MTLBuffer> b_l = alloc_shared(dev, (size_t)M * M * 4u);
            id<MTLBuffer> b_mu = alloc_shared(dev, M * 4u);
            id<MTLBuffer> b_d = alloc_shared(dev, M * 4u);
            id<MTLBuffer> b_g = alloc_shared(dev, M * 4u);
            id<MTLBuffer> b_o = alloc_shared(dev, K * sizeof(bm_fin_var_option));
            id<MTLBuffer> b_pnl = alloc_shared(dev, N * 4u);
            id<MTLBuffer> b_sum = alloc_shared(dev, 16u);
            build_test_chol(M, &rng, (float *)b_l.contents);
            float *mu = (float *)b_mu.contents;
            float *delta = (float *)b_d.contents;
            float *gamma = (float *)b_g.contents;
            for (uint32_t i = 0u; i < M; i++) {
                mu[i] = rand_f32(&rng, -0.001f, 0.001f);
                delta[i] = rand_f32(&rng, -300.0f, 500.0f);
                gamma[i] = rand_f32(&rng, -400.0f, 600.0f);
            }
            bm_fin_var_option *opts = (bm_fin_var_option *)b_o.contents;
            for (uint32_t k = 0u; k < K; k++) {
                opts[k].asset_idx = (k * 7u) % M;
                opts[k].is_put = k & 1u;
                opts[k].position = (k & 1u) ? -8.0f : 10.0f;
                opts[k].spot = 100.0f + (float)k;
                opts[k].strike = 102.0f + (float)k;
                opts[k].rate = 0.04f;
                opts[k].div_yield = 0.01f;
                opts[k].vol = 0.25f;
                opts[k].maturity = 0.5f;
                opts[k].base_price =
                    (float)ref_bsm_f64(opts[k].spot, opts[k].strike,
                                       opts[k].rate, opts[k].div_yield,
                                       opts[k].vol, opts[k].maturity,
                                       (int)opts[k].is_put)
                        .price;
            }
            bm_fin_var_desc vd = {.n_scen = N,
                                  .n_assets = M,
                                  .n_options = K,
                                  .alpha = 0.99f,
                                  .seed = 0x11223344ull + (uint64_t)mi,
                                  .flags = BM_FIN_VAR_ANTITHETIC};
            CHECK(bm_gpu_fin_portfolio_var_f32(
                      gpu_ctx, &vd, (__bridge void *)b_l,
                      (__bridge void *)b_mu, (__bridge void *)b_d,
                      (__bridge void *)b_g, (__bridge void *)b_o,
                      (__bridge void *)b_pnl, (__bridge void *)b_sum, NULL,
                      NULL) == BM_OK,
                  "gpu var M=%u ok", M);
            double *pnl_ref = (double *)malloc(N * sizeof(double));
            double sum_ref[4];
            ref_var_f64(&vd, (const float *)b_l.contents, mu, delta, gamma,
                        opts, pnl_ref, sum_ref);
            const float *gpnl = (const float *)b_pnl.contents;
            const float *gsum = (const float *)b_sum.contents;
            double pn = 0.0, pd_e = 0.0;
            for (uint32_t s = 0u; s < N; s++) {
                double diff = (double)gpnl[s] - pnl_ref[s];
                pn += diff * diff;
                pd_e += pnl_ref[s] * pnl_ref[s];
            }
            double prel = sqrt(pn / fmax(pd_e, 1e-30));
            CHECK(prel < 1e-4, "gpu var M=%u pnl rel_l2=%.3e", M, prel);
            double sn = 0.0, sd = 0.0;
            for (int i = 0; i < 4; i++) {
                double diff = (double)gsum[i] - sum_ref[i];
                sn += diff * diff;
                sd += sum_ref[i] * sum_ref[i];
            }
            double srel = sqrt(sn / fmax(sd, 1e-30));
            CHECK(srel < 1e-4, "gpu var M=%u summary rel_l2=%.3e", M, srel);
            CHECK(gsum[1] >= gsum[0], "gpu var M=%u CVaR >= VaR", M);
            free(pnl_ref);
        }
    }
    (void)q;
}

// ---------------------------------------------------------------------------
// 9. Minimal N=1/B=1 & Full-Slot MTLStorageModePrivate Matrix
// ---------------------------------------------------------------------------

static void test_private_buffer_matrix(id<MTLDevice> dev,
                                       id<MTLCommandQueue> q,
                                       bm_gpu_fin *gpu_ctx,
                                       bm_gpu_fin *auto_ctx,
                                       bm_gpu_fin *cpu_ctx,
                                       bm_gpu_fin *hetero_ctx)
{
    bm_gpu_fin *reject_ctxs[2] = {cpu_ctx, hetero_ctx};
    bm_gpu_fin *accept_ctxs[2] = {gpu_ctx, auto_ctx};

    // --- 1. BSM (N=1 minimal, all 8 slots!) ---
    {
        float f1 = 100.0f, r1 = 0.05f, q1 = 0.01f, v1 = 0.25f, t1 = 1.0f;
        uint8_t ip1 = 0u;
        float z6[6] = {0};
        id<MTLBuffer> sh[8] = {
            alloc_shared(dev, 4u),  alloc_shared(dev, 4u),
            alloc_shared(dev, 4u),  alloc_shared(dev, 4u),
            alloc_shared(dev, 4u),  alloc_shared(dev, 4u),
            alloc_shared(dev, 1u),  alloc_shared(dev, 24u),
        };
        memcpy(sh[0].contents, &f1, 4u);
        memcpy(sh[1].contents, &f1, 4u);
        memcpy(sh[2].contents, &r1, 4u);
        memcpy(sh[3].contents, &q1, 4u);
        memcpy(sh[4].contents, &v1, 4u);
        memcpy(sh[5].contents, &t1, 4u);
        memcpy(sh[6].contents, &ip1, 1u);
        id<MTLBuffer> pr[8] = {
            alloc_private_from(dev, q, &f1, 4u),
            alloc_private_from(dev, q, &f1, 4u),
            alloc_private_from(dev, q, &r1, 4u),
            alloc_private_from(dev, q, &q1, 4u),
            alloc_private_from(dev, q, &v1, 4u),
            alloc_private_from(dev, q, &t1, 4u),
            alloc_private_from(dev, q, &ip1, 1u),
            alloc_private_from(dev, q, z6, 24u),
        };
        bm_fin_bsm_desc bd = {.n = 1u};
        // Reject private on EVERY single slot for CPU and HETERO
        for (int ci = 0; ci < 2; ci++) {
            for (int slot = 0; slot < 8; slot++) {
                id<MTLBuffer> a[8];
                for (int k = 0; k < 8; k++) {
                    a[k] = (k == slot) ? pr[k] : sh[k];
                }
                CHECK(bm_gpu_fin_bsm_greeks_f32(
                          reject_ctxs[ci], &bd, (__bridge void *)a[0],
                          (__bridge void *)a[1], (__bridge void *)a[2],
                          (__bridge void *)a[3], (__bridge void *)a[4],
                          (__bridge void *)a[5], (__bridge void *)a[6],
                          (__bridge void *)a[7], NULL, NULL) == BM_ERR_ARG,
                      "bsm reject private slot=%d ci=%d", slot, ci);
            }
        }
        // Accept ALL private at minimal N=1 for GPU and AUTO
        ref_bsm_out ref = ref_bsm_f64(100.0, 100.0, 0.05, 0.01, 0.25, 1.0, 0);
        for (int ci = 0; ci < 2; ci++) {
            CHECK(bm_gpu_fin_bsm_greeks_f32(
                      accept_ctxs[ci], &bd, (__bridge void *)pr[0],
                      (__bridge void *)pr[1], (__bridge void *)pr[2],
                      (__bridge void *)pr[3], (__bridge void *)pr[4],
                      (__bridge void *)pr[5], (__bridge void *)pr[6],
                      (__bridge void *)pr[7], NULL, NULL) == BM_OK,
                  "bsm all-private N=1 ci=%d", ci);
            float got[6];
            readback_private(dev, q, pr[7], got, 24u);
            CHECK(fabs((double)got[0] - ref.price) < 1e-4,
                  "bsm all-private N=1 price ci=%d", ci);
        }
    }

    // --- 2. Implied Vol (N=1 minimal, all 9 slots!) ---
    {
        float f1 = 100.0f, r1 = 0.05f, q1 = 0.01f, t1 = 1.0f;
        float p1 = (float)ref_bsm_f64(100.0, 100.0, 0.05, 0.01, 0.25, 1.0, 0)
                       .price;
        uint8_t ip1 = 0u, st0 = 0u;
        float z1 = 0.0f;
        id<MTLBuffer> sh[9] = {
            alloc_shared(dev, 4u), alloc_shared(dev, 4u), alloc_shared(dev, 4u),
            alloc_shared(dev, 4u), alloc_shared(dev, 4u), alloc_shared(dev, 4u),
            alloc_shared(dev, 1u), alloc_shared(dev, 4u), alloc_shared(dev, 1u),
        };
        memcpy(sh[0].contents, &p1, 4u);
        memcpy(sh[1].contents, &f1, 4u);
        memcpy(sh[2].contents, &f1, 4u);
        memcpy(sh[3].contents, &r1, 4u);
        memcpy(sh[4].contents, &q1, 4u);
        memcpy(sh[5].contents, &t1, 4u);
        memcpy(sh[6].contents, &ip1, 1u);
        id<MTLBuffer> pr[9] = {
            alloc_private_from(dev, q, &p1, 4u),
            alloc_private_from(dev, q, &f1, 4u),
            alloc_private_from(dev, q, &f1, 4u),
            alloc_private_from(dev, q, &r1, 4u),
            alloc_private_from(dev, q, &q1, 4u),
            alloc_private_from(dev, q, &t1, 4u),
            alloc_private_from(dev, q, &ip1, 1u),
            alloc_private_from(dev, q, &z1, 4u),
            alloc_private_from(dev, q, &st0, 1u),
        };
        bm_fin_iv_desc ivd = {.n = 1u};
        for (int ci = 0; ci < 2; ci++) {
            for (int slot = 0; slot < 9; slot++) {
                id<MTLBuffer> a[9];
                for (int k = 0; k < 9; k++) {
                    a[k] = (k == slot) ? pr[k] : sh[k];
                }
                CHECK(bm_gpu_fin_implied_vol_f32(
                          reject_ctxs[ci], &ivd, (__bridge void *)a[0],
                          (__bridge void *)a[1], (__bridge void *)a[2],
                          (__bridge void *)a[3], (__bridge void *)a[4],
                          (__bridge void *)a[5], (__bridge void *)a[6],
                          (__bridge void *)a[7], (__bridge void *)a[8], NULL,
                          NULL) == BM_ERR_ARG,
                      "iv reject private slot=%d ci=%d", slot, ci);
            }
        }
        for (int ci = 0; ci < 2; ci++) {
            CHECK(bm_gpu_fin_implied_vol_f32(
                      accept_ctxs[ci], &ivd, (__bridge void *)pr[0],
                      (__bridge void *)pr[1], (__bridge void *)pr[2],
                      (__bridge void *)pr[3], (__bridge void *)pr[4],
                      (__bridge void *)pr[5], (__bridge void *)pr[6],
                      (__bridge void *)pr[7], (__bridge void *)pr[8], NULL,
                      NULL) == BM_OK,
                  "iv all-private N=1 ci=%d", ci);
            float got_iv = 0.0f;
            uint8_t got_st = 99u;
            readback_private(dev, q, pr[7], &got_iv, 4u);
            readback_private(dev, q, pr[8], &got_st, 1u);
            CHECK(got_st == BM_FIN_IV_CONVERGED && fabsf(got_iv - 0.25f) < 1e-4f,
                  "iv all-private N=1 val=%.6f st=%u", got_iv, got_st);
        }
    }

    // --- 3. 1D PDE (B=1 minimal, all 4 slots!) ---
    {
        bm_fin_pde1d_contract c = {.spot = 100.0f,
                                   .strike = 100.0f,
                                   .rate = 0.05f,
                                   .vol = 0.25f,
                                   .maturity = 1.0f,
                                   .is_put = 1u,
                                   .exercise = BM_FIN_AMERICAN};
        float z = 0.0f;
        id<MTLBuffer> sh[4] = {alloc_shared(dev, sizeof c),
                               alloc_shared(dev, 4u), alloc_shared(dev, 4u),
                               alloc_shared(dev, 4u)};
        memcpy(sh[0].contents, &c, sizeof c);
        id<MTLBuffer> pr[4] = {alloc_private_from(dev, q, &c, sizeof c),
                               alloc_private_from(dev, q, &z, 4u),
                               alloc_private_from(dev, q, &z, 4u),
                               alloc_private_from(dev, q, &z, 4u)};
        bm_fin_pde1d_desc pd = {.batch = 1u, .n_s = 64u, .n_t = 32u};
        for (int ci = 0; ci < 2; ci++) {
            for (int slot = 0; slot < 4; slot++) {
                id<MTLBuffer> a[4];
                for (int k = 0; k < 4; k++) {
                    a[k] = (k == slot) ? pr[k] : sh[k];
                }
                CHECK(bm_gpu_fin_pde_1d_f32(
                          reject_ctxs[ci], &pd, (__bridge void *)a[0],
                          (__bridge void *)a[1], (__bridge void *)a[2],
                          (__bridge void *)a[3], NULL, NULL) == BM_ERR_ARG,
                      "pde1d reject private slot=%d ci=%d", slot, ci);
            }
        }
        double rp, rd, rg;
        ref_pde1d_f64(&c, 64u, 32u, &rp, &rd, &rg);
        for (int ci = 0; ci < 2; ci++) {
            CHECK(bm_gpu_fin_pde_1d_f32(
                      accept_ctxs[ci], &pd, (__bridge void *)pr[0],
                      (__bridge void *)pr[1], (__bridge void *)pr[2],
                      (__bridge void *)pr[3], NULL, NULL) == BM_OK,
                  "pde1d all-private B=1 ci=%d", ci);
            float gp = 0.0f;
            readback_private(dev, q, pr[1], &gp, 4u);
            CHECK(fabs((double)gp - rp) < 1e-3, "pde1d all-private B=1 val");
        }
    }

    // --- 4. 2D Heston ADI (B=1 minimal, both slots!) ---
    {
        bm_fin_heston_contract hc = {.spot = 100.0f,
                                     .strike = 100.0f,
                                     .rate = 0.05f,
                                     .v0 = 0.04f,
                                     .kappa = 2.0f,
                                     .eta = 0.04f,
                                     .sigma_v = 0.3f,
                                     .rho = -0.7f,
                                     .maturity = 1.0f};
        float z = 0.0f;
        id<MTLBuffer> sh[2] = {alloc_shared(dev, sizeof hc),
                               alloc_shared(dev, 4u)};
        memcpy(sh[0].contents, &hc, sizeof hc);
        id<MTLBuffer> pr[2] = {alloc_private_from(dev, q, &hc, sizeof hc),
                               alloc_private_from(dev, q, &z, 4u)};
        bm_fin_heston_desc hd = {
            .batch = 1u, .n_s = 32u, .n_v = 16u, .n_t = 16u, .theta = 0.5f};
        for (int ci = 0; ci < 2; ci++) {
            for (int slot = 0; slot < 2; slot++) {
                id<MTLBuffer> a0 = slot == 0 ? pr[0] : sh[0];
                id<MTLBuffer> a1 = slot == 1 ? pr[1] : sh[1];
                CHECK(bm_gpu_fin_heston_adi_f32(
                          reject_ctxs[ci], &hd, (__bridge void *)a0,
                          (__bridge void *)a1, NULL, NULL) == BM_ERR_ARG,
                      "heston reject private slot=%d ci=%d", slot, ci);
            }
        }
        double ref = ref_heston_adi_f64(&hc, &hd);
        for (int ci = 0; ci < 2; ci++) {
            CHECK(bm_gpu_fin_heston_adi_f32(
                      accept_ctxs[ci], &hd, (__bridge void *)pr[0],
                      (__bridge void *)pr[1], NULL, NULL) == BM_OK,
                  "heston all-private B=1 ci=%d", ci);
            float gp = 0.0f;
            readback_private(dev, q, pr[1], &gp, 4u);
            CHECK(fabs((double)gp - ref) < 1e-3, "heston all-private B=1 val");
        }
    }

    // --- 5. LSM (1 slot) ---
    {
        float z4[4] = {0};
        id<MTLBuffer> pr = alloc_private_from(dev, q, z4, 16u);
        bm_fin_lsm_desc ld = {.n_paths = 512u,
                              .n_steps = 8u,
                              .is_put = 1u,
                              .spot = 100.0f,
                              .strike = 100.0f,
                              .rate = 0.05f,
                              .vol = 0.25f,
                              .maturity = 1.0f,
                              .seed = 7u,
                              .flags = BM_FIN_LSM_ANTITHETIC};
        for (int ci = 0; ci < 2; ci++) {
            CHECK(bm_gpu_fin_lsm_american_f32(reject_ctxs[ci], &ld,
                                              (__bridge void *)pr, NULL,
                                              NULL) == BM_ERR_ARG,
                  "lsm reject private ci=%d", ci);
        }
        double ref[4];
        ref_lsm_f64(&ld, ref);
        for (int ci = 0; ci < 2; ci++) {
            CHECK(bm_gpu_fin_lsm_american_f32(accept_ctxs[ci], &ld,
                                              (__bridge void *)pr, NULL,
                                              NULL) == BM_OK,
                  "lsm all-private ci=%d", ci);
            float got[4];
            readback_private(dev, q, pr, got, 16u);
            CHECK(fabs((double)got[0] - ref[0]) < 1e-2, "lsm all-private val");
        }
    }

    // --- 6. Portfolio VaR (minimal N=2, M=1, K=1 -> all 7 slots!) ---
    {
        float l1 = 0.02f, mu1 = 0.001f, d1 = 100.0f, g1 = 50.0f;
        bm_fin_var_option opt = {.asset_idx = 0u,
                                 .is_put = 0u,
                                 .position = 1.0f,
                                 .spot = 100.0f,
                                 .strike = 100.0f,
                                 .rate = 0.04f,
                                 .vol = 0.2f,
                                 .maturity = 1.0f,
                                 .base_price = 9.9f};
        float z4[4] = {0};
        id<MTLBuffer> sh[7] = {
            alloc_shared(dev, 4u),        alloc_shared(dev, 4u),
            alloc_shared(dev, 4u),        alloc_shared(dev, 4u),
            alloc_shared(dev, sizeof opt), alloc_shared(dev, 8u),
            alloc_shared(dev, 16u),
        };
        memcpy(sh[0].contents, &l1, 4u);
        memcpy(sh[1].contents, &mu1, 4u);
        memcpy(sh[2].contents, &d1, 4u);
        memcpy(sh[3].contents, &g1, 4u);
        memcpy(sh[4].contents, &opt, sizeof opt);
        id<MTLBuffer> pr[7] = {
            alloc_private_from(dev, q, &l1, 4u),
            alloc_private_from(dev, q, &mu1, 4u),
            alloc_private_from(dev, q, &d1, 4u),
            alloc_private_from(dev, q, &g1, 4u),
            alloc_private_from(dev, q, &opt, sizeof opt),
            alloc_private_from(dev, q, z4, 8u),
            alloc_private_from(dev, q, z4, 16u),
        };
        bm_fin_var_desc vd = {
            .n_scen = 2u, .n_assets = 1u, .n_options = 1u, .alpha = 0.95f};
        for (int ci = 0; ci < 2; ci++) {
            for (int slot = 0; slot < 7; slot++) {
                id<MTLBuffer> a[7];
                for (int k = 0; k < 7; k++) {
                    a[k] = (k == slot) ? pr[k] : sh[k];
                }
                CHECK(bm_gpu_fin_portfolio_var_f32(
                          reject_ctxs[ci], &vd, (__bridge void *)a[0],
                          (__bridge void *)a[1], (__bridge void *)a[2],
                          (__bridge void *)a[3], (__bridge void *)a[4],
                          (__bridge void *)a[5], (__bridge void *)a[6], NULL,
                          NULL) == BM_ERR_ARG,
                      "var reject private slot=%d ci=%d", slot, ci);
            }
        }
        double ref_pnl[2], ref_sum[4];
        ref_var_f64(&vd, &l1, &mu1, &d1, &g1, &opt, ref_pnl, ref_sum);
        for (int ci = 0; ci < 2; ci++) {
            CHECK(bm_gpu_fin_portfolio_var_f32(
                      accept_ctxs[ci], &vd, (__bridge void *)pr[0],
                      (__bridge void *)pr[1], (__bridge void *)pr[2],
                      (__bridge void *)pr[3], (__bridge void *)pr[4],
                      (__bridge void *)pr[5], (__bridge void *)pr[6], NULL,
                      NULL) == BM_OK,
                  "var all-private N=2 M=1 ci=%d", ci);
            float got_sum[4];
            readback_private(dev, q, pr[6], got_sum, 16u);
            CHECK(fabs((double)got_sum[0] - ref_sum[0]) < 1e-3,
                  "var all-private N=2 M=1 val");
        }
    }
}

// ---------------------------------------------------------------------------
// 10. Extreme 0.01 / 0.99 Odd-Size Hetero Splits & Shape-Key Recalibration
// ---------------------------------------------------------------------------

static void test_hetero_extreme_splits(id<MTLDevice> dev,
                                       bm_gpu_fin *hetero_ctx)
{
    CHECK(bm_gpu_fin_set_split(hetero_ctx, -0.1f) == BM_ERR_ARG, "split < 0");
    CHECK(bm_gpu_fin_set_split(hetero_ctx, 1.0f) == BM_ERR_ARG, "split >= 1");
    CHECK(bm_gpu_fin_set_split(hetero_ctx, NAN) == BM_ERR_ARG, "split NaN");

    float splits[3] = {0.01f, 0.99f, 0.0f};
    uint64_t rng = 0x9876543210ABCDEFull;

    // 1. Multi-plane odd-length BSM (N=1003) + shape-key reuse (N=1003, 2005, 1003)
    {
        uint32_t ns[3] = {1003u, 2005u, 1003u};
        for (int si = 0; si < 3; si++) {
            const uint32_t n = ns[si];
            id<MTLBuffer> b_s = alloc_shared(dev, n * 4u);
            id<MTLBuffer> b_k = alloc_shared(dev, n * 4u);
            id<MTLBuffer> b_r = alloc_shared(dev, n * 4u);
            id<MTLBuffer> b_v = alloc_shared(dev, n * 4u);
            id<MTLBuffer> b_t = alloc_shared(dev, n * 4u);
            id<MTLBuffer> b_out = alloc_shared(dev, 6u * n * 4u);
            float *s = (float *)b_s.contents;
            float *k = (float *)b_k.contents;
            float *r = (float *)b_r.contents;
            float *v = (float *)b_v.contents;
            float *t = (float *)b_t.contents;
            for (uint32_t i = 0u; i < n; i++) {
                s[i] = rand_f32(&rng, 50.0f, 150.0f);
                k[i] = rand_f32(&rng, 60.0f, 140.0f);
                r[i] = 0.04f;
                v[i] = 0.25f;
                t[i] = 1.0f;
            }
            float *cpu_ref = (float *)malloc(6u * n * 4u);
            bm_fin_bsm_desc bd = {.n = n};
            CHECK(bm_cpu_fin_bsm_greeks_f32(&bd, s, k, r, NULL, v, t, NULL,
                                            cpu_ref, NULL) == BM_OK,
                  "hetero bsm ref");
            for (int f = 0; f < 3; f++) {
                CHECK(bm_gpu_fin_set_split(hetero_ctx, splits[f]) == BM_OK,
                      "set split");
                memset(b_out.contents, 0xCC, 6u * n * 4u);
                CHECK(bm_gpu_fin_bsm_greeks_f32(
                          hetero_ctx, &bd, (__bridge void *)b_s,
                          (__bridge void *)b_k, (__bridge void *)b_r, NULL,
                          (__bridge void *)b_v, (__bridge void *)b_t, NULL,
                          (__bridge void *)b_out, NULL, NULL) == BM_OK,
                      "hetero bsm n=%u split=%.2f", n, splits[f]);
                const float *got = (const float *)b_out.contents;
                double max_e = 0.0;
                for (size_t i = 0u; i < 6u * (size_t)n; i++) {
                    double e = fabs((double)got[i] - (double)cpu_ref[i]) /
                               fmax(1.0, fabs((double)cpu_ref[i]));
                    if (e > max_e) {
                        max_e = e;
                    }
                }
                CHECK(max_e < 1e-5, "hetero bsm n=%u split=%.2f err=%.3e", n,
                      splits[f], max_e);
            }
            free(cpu_ref);
        }
    }

    // 2. Odd-length IV (N=1027 with status_out)
    {
        const uint32_t n = 1027u;
        id<MTLBuffer> b_p = alloc_shared(dev, n * 4u);
        id<MTLBuffer> b_s = alloc_shared(dev, n * 4u);
        id<MTLBuffer> b_k = alloc_shared(dev, n * 4u);
        id<MTLBuffer> b_r = alloc_shared(dev, n * 4u);
        id<MTLBuffer> b_t = alloc_shared(dev, n * 4u);
        id<MTLBuffer> b_iv = alloc_shared(dev, n * 4u);
        id<MTLBuffer> b_st = alloc_shared(dev, n);
        float *p = (float *)b_p.contents, *s = (float *)b_s.contents,
              *k = (float *)b_k.contents, *r = (float *)b_r.contents,
              *t = (float *)b_t.contents;
        for (uint32_t i = 0u; i < n; i++) {
            s[i] = 100.0f;
            k[i] = 80.0f + (float)(i % 41u);
            r[i] = 0.05f;
            t[i] = 1.0f;
            p[i] = (float)ref_bsm_f64(s[i], k[i], r[i], 0.0, 0.30, t[i], 0)
                       .price;
        }
        bm_fin_iv_desc ivd = {.n = n};
        for (int f = 0; f < 3; f++) {
            CHECK(bm_gpu_fin_set_split(hetero_ctx, splits[f]) == BM_OK,
                  "set split iv");
            CHECK(bm_gpu_fin_implied_vol_f32(
                      hetero_ctx, &ivd, (__bridge void *)b_p,
                      (__bridge void *)b_s, (__bridge void *)b_k,
                      (__bridge void *)b_r, NULL, (__bridge void *)b_t, NULL,
                      (__bridge void *)b_iv, (__bridge void *)b_st, NULL,
                      NULL) == BM_OK,
                  "hetero iv split=%.2f", splits[f]);
            const float *iv = (const float *)b_iv.contents;
            const uint8_t *st = (const uint8_t *)b_st.contents;
            for (uint32_t i = 0u; i < n; i++) {
                CHECK(st[i] == BM_FIN_IV_CONVERGED &&
                          fabsf(iv[i] - 0.30f) < 1e-4f,
                      "hetero iv[%u] split=%.2f", i, splits[f]);
            }
        }
    }

    // 3. Odd-batch 1D PDE (B=67) & Heston (B=65)
    {
        const uint32_t B = 67u;
        id<MTLBuffer> b_c = alloc_shared(dev, B * sizeof(bm_fin_pde1d_contract));
        id<MTLBuffer> b_p = alloc_shared(dev, B * 4u);
        bm_fin_pde1d_contract *cs = (bm_fin_pde1d_contract *)b_c.contents;
        for (uint32_t b = 0u; b < B; b++) {
            memset(&cs[b], 0, sizeof cs[b]);
            cs[b].spot = 100.0f;
            cs[b].strike = 85.0f + 0.5f * (float)b;
            cs[b].rate = 0.05f;
            cs[b].vol = 0.25f;
            cs[b].maturity = 1.0f;
            cs[b].is_put = b & 1u;
            cs[b].exercise = BM_FIN_AMERICAN;
        }
        float ref_p[67];
        bm_fin_pde1d_desc pd = {.batch = B, .n_s = 64u, .n_t = 32u};
        CHECK(bm_cpu_fin_pde_1d_f32(&pd, cs, ref_p, NULL, NULL, NULL) == BM_OK,
              "hetero pde1d ref");
        for (int f = 0; f < 3; f++) {
            CHECK(bm_gpu_fin_set_split(hetero_ctx, splits[f]) == BM_OK,
                  "set split pde1d");
            CHECK(bm_gpu_fin_pde_1d_f32(hetero_ctx, &pd, (__bridge void *)b_c,
                                        (__bridge void *)b_p, NULL, NULL, NULL,
                                        NULL) == BM_OK,
                  "hetero pde1d split=%.2f", splits[f]);
            const float *gp = (const float *)b_p.contents;
            for (uint32_t b = 0u; b < B; b++) {
                CHECK(fabsf(gp[b] - ref_p[b]) < 1e-3f * fmaxf(1.0f, ref_p[b]),
                      "hetero pde1d[%u] split=%.2f", b, splits[f]);
            }
        }
    }
    {
        const uint32_t B = 65u;
        id<MTLBuffer> b_c =
            alloc_shared(dev, B * sizeof(bm_fin_heston_contract));
        id<MTLBuffer> b_p = alloc_shared(dev, B * 4u);
        bm_fin_heston_contract *cs = (bm_fin_heston_contract *)b_c.contents;
        for (uint32_t b = 0u; b < B; b++) {
            memset(&cs[b], 0, sizeof cs[b]);
            cs[b].spot = 100.0f;
            cs[b].strike = 90.0f + 0.3f * (float)b;
            cs[b].rate = 0.04f;
            cs[b].v0 = 0.04f;
            cs[b].kappa = 2.0f;
            cs[b].eta = 0.04f;
            cs[b].sigma_v = 0.3f;
            cs[b].rho = -0.6f;
            cs[b].maturity = 0.5f;
            cs[b].is_put = b & 1u;
        }
        float ref_p[65];
        bm_fin_heston_desc hd = {
            .batch = B, .n_s = 32u, .n_v = 16u, .n_t = 16u, .theta = 0.5f};
        CHECK(bm_cpu_fin_heston_adi_f32(&hd, cs, ref_p, NULL) == BM_OK,
              "hetero heston ref");
        for (int f = 0; f < 3; f++) {
            CHECK(bm_gpu_fin_set_split(hetero_ctx, splits[f]) == BM_OK,
                  "set split heston");
            CHECK(bm_gpu_fin_heston_adi_f32(
                      hetero_ctx, &hd, (__bridge void *)b_c,
                      (__bridge void *)b_p, NULL, NULL) == BM_OK,
                  "hetero heston split=%.2f", splits[f]);
            const float *gp = (const float *)b_p.contents;
            for (uint32_t b = 0u; b < B; b++) {
                CHECK(fabsf(gp[b] - ref_p[b]) < 1e-3f * fmaxf(1.0f, ref_p[b]),
                      "hetero heston[%u] split=%.2f", b, splits[f]);
            }
        }
    }

    // 4. Portfolio VaR hetero (N_scen = 4128)
    {
        const uint32_t N = 4128u, M = 32u;
        id<MTLBuffer> b_l = alloc_shared(dev, M * M * 4u);
        id<MTLBuffer> b_d = alloc_shared(dev, M * 4u);
        id<MTLBuffer> b_pnl = alloc_shared(dev, N * 4u);
        id<MTLBuffer> b_sum = alloc_shared(dev, 16u);
        build_test_chol(M, &rng, (float *)b_l.contents);
        float *delta = (float *)b_d.contents;
        for (uint32_t i = 0u; i < M; i++) {
            delta[i] = rand_f32(&rng, -200.0f, 300.0f);
        }
        bm_fin_var_desc vd = {.n_scen = N,
                              .n_assets = M,
                              .n_options = 0u,
                              .alpha = 0.99f,
                              .seed = 0x5555ull,
                              .flags = BM_FIN_VAR_ANTITHETIC};
        double ref_sum[4];
        ref_var_f64(&vd, (const float *)b_l.contents, NULL, delta, NULL, NULL,
                    NULL, ref_sum);
        for (int f = 0; f < 3; f++) {
            CHECK(bm_gpu_fin_set_split(hetero_ctx, splits[f]) == BM_OK,
                  "set split var");
            CHECK(bm_gpu_fin_portfolio_var_f32(
                      hetero_ctx, &vd, (__bridge void *)b_l, NULL,
                      (__bridge void *)b_d, NULL, NULL, (__bridge void *)b_pnl,
                      (__bridge void *)b_sum, NULL, NULL) == BM_OK,
                  "hetero var split=%.2f", splits[f]);
            const float *gs = (const float *)b_sum.contents;
            CHECK(fabs((double)gs[0] - ref_sum[0]) <
                      1e-3 * fmax(1.0, fabs(ref_sum[0])),
                  "hetero var VaR split=%.2f", splits[f]);
            CHECK(fabs((double)gs[1] - ref_sum[1]) <
                      1e-3 * fmax(1.0, fabs(ref_sum[1])),
                  "hetero var CVaR split=%.2f", splits[f]);
            CHECK(gs[1] >= gs[0], "hetero var CVaR >= VaR");
        }
    }
    CHECK(bm_gpu_fin_set_split(hetero_ctx, 0.0f) == BM_OK, "restore adaptive");
}

// ---------------------------------------------------------------------------
// 11. Single-CB Chaining of ALL 6 _encode APIs + 0xA5 Guard Canaries (off=8u)
// ---------------------------------------------------------------------------

static void test_single_cb_encode_canaries(id<MTLDevice> dev,
                                           id<MTLCommandQueue> q,
                                           bm_gpu_fin *gpu_ctx)
{
    const size_t off8 = 8u;
    const size_t off1 = 1u;
    const size_t pad = 64u;
    uint64_t rng = 0x3141592653589793ull;

    // 1. BSM inputs & canary output (n=131, out_off=8u)
    const uint32_t n_bsm = 131u;
    id<MTLBuffer> bsm_s = alloc_shared(dev, off8 + n_bsm * 4u + pad);
    id<MTLBuffer> bsm_k = alloc_shared(dev, off8 + n_bsm * 4u + pad);
    id<MTLBuffer> bsm_r = alloc_shared(dev, off8 + n_bsm * 4u + pad);
    id<MTLBuffer> bsm_v = alloc_shared(dev, off8 + n_bsm * 4u + pad);
    id<MTLBuffer> bsm_t = alloc_shared(dev, off8 + n_bsm * 4u + pad);
    size_t bsm_out_bytes = (size_t)n_bsm * 24u;
    size_t bsm_out_tot = off8 + bsm_out_bytes + pad;
    id<MTLBuffer> bsm_out = alloc_shared(dev, bsm_out_tot);
    memset(bsm_out.contents, 0xA5, bsm_out_tot);
    float *fs = (float *)((uint8_t *)bsm_s.contents + off8);
    float *fk = (float *)((uint8_t *)bsm_k.contents + off8);
    float *fr = (float *)((uint8_t *)bsm_r.contents + off8);
    float *fv = (float *)((uint8_t *)bsm_v.contents + off8);
    float *ft = (float *)((uint8_t *)bsm_t.contents + off8);
    for (uint32_t i = 0u; i < n_bsm; i++) {
        fs[i] = 100.0f;
        fk[i] = 85.0f + 0.25f * (float)i;
        fr[i] = 0.05f;
        fv[i] = 0.25f;
        ft[i] = 1.0f;
    }

    // 2. IV chained directly from BSM price plane! (iv_off=8u, status_off=1u)
    size_t iv_out_tot = off8 + (size_t)n_bsm * 4u + pad;
    size_t iv_st_tot = off1 + (size_t)n_bsm + pad;
    id<MTLBuffer> iv_out = alloc_shared(dev, iv_out_tot);
    id<MTLBuffer> iv_st = alloc_shared(dev, iv_st_tot);
    memset(iv_out.contents, 0xA5, iv_out_tot);
    memset(iv_st.contents, 0xA5, iv_st_tot);

    // 3. PDE1D (B=5, out_off=8u on price/delta/gamma)
    const uint32_t b_pde = 5u;
    id<MTLBuffer> pde_c =
        alloc_shared(dev, off8 + b_pde * sizeof(bm_fin_pde1d_contract) + pad);
    bm_fin_pde1d_contract *pcs =
        (bm_fin_pde1d_contract *)((uint8_t *)pde_c.contents + off8);
    for (uint32_t b = 0u; b < b_pde; b++) {
        memset(&pcs[b], 0, sizeof pcs[b]);
        pcs[b].spot = 100.0f;
        pcs[b].strike = 95.0f + 2.5f * (float)b;
        pcs[b].rate = 0.05f;
        pcs[b].vol = 0.25f;
        pcs[b].maturity = 1.0f;
        pcs[b].is_put = b & 1u;
        pcs[b].exercise = BM_FIN_AMERICAN;
    }
    size_t pde_out_tot = off8 + (size_t)b_pde * 4u + pad;
    id<MTLBuffer> pde_p = alloc_shared(dev, pde_out_tot);
    id<MTLBuffer> pde_d = alloc_shared(dev, pde_out_tot);
    id<MTLBuffer> pde_g = alloc_shared(dev, pde_out_tot);
    memset(pde_p.contents, 0xA5, pde_out_tot);
    memset(pde_d.contents, 0xA5, pde_out_tot);
    memset(pde_g.contents, 0xA5, pde_out_tot);

    // 4. Heston ADI (B=3, out_off=8u)
    const uint32_t b_hes = 3u;
    id<MTLBuffer> hes_c =
        alloc_shared(dev, off8 + b_hes * sizeof(bm_fin_heston_contract) + pad);
    bm_fin_heston_contract *hcs =
        (bm_fin_heston_contract *)((uint8_t *)hes_c.contents + off8);
    for (uint32_t b = 0u; b < b_hes; b++) {
        memset(&hcs[b], 0, sizeof hcs[b]);
        hcs[b].spot = 100.0f;
        hcs[b].strike = 95.0f + 5.0f * (float)b;
        hcs[b].rate = 0.05f;
        hcs[b].v0 = 0.04f;
        hcs[b].kappa = 2.0f;
        hcs[b].eta = 0.04f;
        hcs[b].sigma_v = 0.3f;
        hcs[b].rho = -0.7f;
        hcs[b].maturity = 1.0f;
    }
    size_t hes_out_tot = off8 + (size_t)b_hes * 4u + pad;
    id<MTLBuffer> hes_p = alloc_shared(dev, hes_out_tot);
    memset(hes_p.contents, 0xA5, hes_out_tot);

    // 5. LSM (summary_out_off=8u, 16 B)
    size_t lsm_out_tot = off8 + 16u + pad;
    id<MTLBuffer> lsm_sum = alloc_shared(dev, lsm_out_tot);
    memset(lsm_sum.contents, 0xA5, lsm_out_tot);

    // 6. Portfolio VaR (pnl_out_off=8u, summary_out_off=8u, 16 B)
    const uint32_t n_var = 2048u, m_var = 16u;
    id<MTLBuffer> var_l = alloc_shared(dev, off8 + m_var * m_var * 4u + pad);
    id<MTLBuffer> var_d = alloc_shared(dev, off8 + m_var * 4u + pad);
    build_test_chol(m_var, &rng, (float *)((uint8_t *)var_l.contents + off8));
    float *vd_ptr = (float *)((uint8_t *)var_d.contents + off8);
    for (uint32_t i = 0u; i < m_var; i++) {
        vd_ptr[i] = 100.0f;
    }
    size_t var_pnl_tot = off8 + (size_t)n_var * 4u + pad;
    size_t var_sum_tot = off8 + 16u + pad;
    id<MTLBuffer> var_pnl = alloc_shared(dev, var_pnl_tot);
    id<MTLBuffer> var_sum = alloc_shared(dev, var_sum_tot);
    memset(var_pnl.contents, 0xA5, var_pnl_tot);
    memset(var_sum.contents, 0xA5, var_sum_tot);

    bm_fin_bsm_desc bd = {.n = n_bsm};
    bm_fin_iv_desc ivd = {.n = n_bsm};
    bm_fin_pde1d_desc pd = {.batch = b_pde, .n_s = 64u, .n_t = 32u};
    bm_fin_heston_desc hd = {
        .batch = b_hes, .n_s = 32u, .n_v = 16u, .n_t = 16u, .theta = 0.5f};
    bm_fin_lsm_desc ld = {.n_paths = 1024u,
                          .n_steps = 12u,
                          .is_put = 1u,
                          .spot = 100.0f,
                          .strike = 100.0f,
                          .rate = 0.05f,
                          .vol = 0.25f,
                          .maturity = 1.0f,
                          .seed = 0x4242ull,
                          .flags = BM_FIN_LSM_ANTITHETIC};
    bm_fin_var_desc vd = {.n_scen = n_var,
                          .n_assets = m_var,
                          .n_options = 0u,
                          .alpha = 0.95f,
                          .seed = 0x8888ull,
                          .flags = BM_FIN_VAR_ANTITHETIC};

    // Chain ALL 6 encoders into ONE command buffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_fin_bsm_greeks_f32_encode(
              gpu_ctx, (__bridge void *)cb, &bd, (__bridge void *)bsm_s, off8,
              (__bridge void *)bsm_k, off8, (__bridge void *)bsm_r, off8, NULL,
              0u, (__bridge void *)bsm_v, off8, (__bridge void *)bsm_t, off8,
              NULL, 0u, (__bridge void *)bsm_out, off8) == BM_OK,
          "encode 1 bsm");
    CHECK(bm_gpu_fin_implied_vol_f32_encode(
              gpu_ctx, (__bridge void *)cb, &ivd, (__bridge void *)bsm_out, off8,
              (__bridge void *)bsm_s, off8, (__bridge void *)bsm_k, off8,
              (__bridge void *)bsm_r, off8, NULL, 0u, (__bridge void *)bsm_t,
              off8, NULL, 0u, (__bridge void *)iv_out, off8,
              (__bridge void *)iv_st, off1) == BM_OK,
          "encode 2 iv chained from bsm");
    CHECK(bm_gpu_fin_pde_1d_f32_encode(
              gpu_ctx, (__bridge void *)cb, &pd, (__bridge void *)pde_c, off8,
              (__bridge void *)pde_p, off8, (__bridge void *)pde_d, off8,
              (__bridge void *)pde_g, off8) == BM_OK,
          "encode 3 pde1d");
    CHECK(bm_gpu_fin_heston_adi_f32_encode(
              gpu_ctx, (__bridge void *)cb, &hd, (__bridge void *)hes_c, off8,
              (__bridge void *)hes_p, off8) == BM_OK,
          "encode 4 heston");
    CHECK(bm_gpu_fin_lsm_american_f32_encode(
              gpu_ctx, (__bridge void *)cb, &ld, (__bridge void *)lsm_sum,
              off8) == BM_OK,
          "encode 5 lsm");
    CHECK(bm_gpu_fin_portfolio_var_f32_encode(
              gpu_ctx, (__bridge void *)cb, &vd, (__bridge void *)var_l, off8,
              NULL, 0u, (__bridge void *)var_d, off8, NULL, 0u, NULL, 0u,
              (__bridge void *)var_pnl, off8, (__bridge void *)var_sum,
              off8) == BM_OK,
          "encode 6 var");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "single-CB status ok");

    check_canaries(bsm_out, off8, bsm_out_bytes, bsm_out_tot, "bsm_out");
    check_canaries(iv_out, off8, (size_t)n_bsm * 4u, iv_out_tot, "iv_out");
    check_canaries(iv_st, off1, (size_t)n_bsm, iv_st_tot, "iv_st");
    check_canaries(pde_p, off8, (size_t)b_pde * 4u, pde_out_tot, "pde_p");
    check_canaries(pde_d, off8, (size_t)b_pde * 4u, pde_out_tot, "pde_d");
    check_canaries(pde_g, off8, (size_t)b_pde * 4u, pde_out_tot, "pde_g");
    check_canaries(hes_p, off8, (size_t)b_hes * 4u, hes_out_tot, "hes_p");
    check_canaries(lsm_sum, off8, 16u, lsm_out_tot, "lsm_sum");
    check_canaries(var_pnl, off8, (size_t)n_var * 4u, var_pnl_tot, "var_pnl");
    check_canaries(var_sum, off8, 16u, var_sum_tot, "var_sum");

    // Verify chained IV recovered exact 0.25 volatility from BSM output
    const float *got_iv = (const float *)((const uint8_t *)iv_out.contents + off8);
    const uint8_t *got_st = (const uint8_t *)iv_st.contents + off1;
    for (uint32_t i = 0u; i < n_bsm; i++) {
        CHECK(got_st[i] == BM_FIN_IV_CONVERGED &&
                  fabsf(got_iv[i] - 0.25f) < 1e-4f,
              "chained iv[%u]=%.6f", i, got_iv[i]);
    }
    const float *got_var =
        (const float *)((const uint8_t *)var_sum.contents + off8);
    CHECK(got_var[1] >= got_var[0] && isfinite(got_var[0]),
          "chained var coherent");
}

// ---------------------------------------------------------------------------
// 12. 4-Caller Shared-Handle GPU / HETERO / _encode TSan Stress
// ---------------------------------------------------------------------------

typedef struct gpu_tsan_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_fin *gpu_ctx;
    bm_gpu_fin *hetero_ctx;
    uint32_t tid;
    int err;
} gpu_tsan_arg;

static void *gpu_tsan_worker(void *arg)
{
    gpu_tsan_arg *a = (gpu_tsan_arg *)arg;
    @autoreleasepool {
        uint64_t rng = 0x7000ull + (uint64_t)a->tid * 997ull;
        const uint32_t n = 1025u;
        id<MTLBuffer> b_s = alloc_shared(a->dev, n * 4u);
        id<MTLBuffer> b_k = alloc_shared(a->dev, n * 4u);
        id<MTLBuffer> b_r = alloc_shared(a->dev, n * 4u);
        id<MTLBuffer> b_v = alloc_shared(a->dev, n * 4u);
        id<MTLBuffer> b_t = alloc_shared(a->dev, n * 4u);
        id<MTLBuffer> b_out = alloc_shared(a->dev, 6u * n * 4u);
        id<MTLBuffer> b_iv = alloc_shared(a->dev, n * 4u);
        float *s = (float *)b_s.contents, *k = (float *)b_k.contents,
              *r = (float *)b_r.contents, *v = (float *)b_v.contents,
              *t = (float *)b_t.contents;
        for (uint32_t i = 0u; i < n; i++) {
            s[i] = 100.0f;
            k[i] = 95.0f + (float)(i % 15u);
            r[i] = 0.04f;
            v[i] = 0.25f;
            t[i] = 1.0f;
        }
        bm_fin_bsm_desc bd = {.n = n};
        bm_fin_iv_desc ivd = {.n = n};
        bm_fin_pde1d_desc pd = {.batch = 4u, .n_s = 64u, .n_t = 24u};
        id<MTLBuffer> b_pc =
            alloc_shared(a->dev, 4u * sizeof(bm_fin_pde1d_contract));
        id<MTLBuffer> b_pp = alloc_shared(a->dev, 16u);
        bm_fin_pde1d_contract *pcs = (bm_fin_pde1d_contract *)b_pc.contents;
        for (uint32_t b = 0u; b < 4u; b++) {
            memset(&pcs[b], 0, sizeof pcs[b]);
            pcs[b].spot = 100.0f;
            pcs[b].strike = 100.0f;
            pcs[b].rate = 0.05f;
            pcs[b].vol = 0.25f;
            pcs[b].maturity = 1.0f;
            pcs[b].is_put = b & 1u;
            pcs[b].exercise = BM_FIN_AMERICAN;
        }
        bm_fin_heston_desc hd = {
            .batch = 2u, .n_s = 32u, .n_v = 16u, .n_t = 12u, .theta = 0.5f};
        id<MTLBuffer> b_hc =
            alloc_shared(a->dev, 2u * sizeof(bm_fin_heston_contract));
        id<MTLBuffer> b_hp = alloc_shared(a->dev, 8u);
        bm_fin_heston_contract *hcs = (bm_fin_heston_contract *)b_hc.contents;
        for (uint32_t b = 0u; b < 2u; b++) {
            memset(&hcs[b], 0, sizeof hcs[b]);
            hcs[b].spot = 100.0f;
            hcs[b].strike = 100.0f;
            hcs[b].rate = 0.05f;
            hcs[b].v0 = 0.04f;
            hcs[b].kappa = 2.0f;
            hcs[b].eta = 0.04f;
            hcs[b].sigma_v = 0.3f;
            hcs[b].rho = -0.6f;
            hcs[b].maturity = 1.0f;
        }
        bm_fin_lsm_desc ld = {.n_paths = 512u,
                              .n_steps = 8u,
                              .is_put = 1u,
                              .spot = 100.0f,
                              .strike = 100.0f,
                              .rate = 0.05f,
                              .vol = 0.25f,
                              .maturity = 1.0f,
                              .seed = 100u + a->tid,
                              .flags = BM_FIN_LSM_ANTITHETIC};
        id<MTLBuffer> b_ls = alloc_shared(a->dev, 16u);

        const uint32_t M = 16u;
        id<MTLBuffer> b_vl = alloc_shared(a->dev, M * M * 4u);
        id<MTLBuffer> b_vd = alloc_shared(a->dev, M * 4u);
        id<MTLBuffer> b_vs = alloc_shared(a->dev, 16u);
        build_test_chol(M, &rng, (float *)b_vl.contents);
        for (uint32_t i = 0u; i < M; i++) {
            ((float *)b_vd.contents)[i] = 100.0f;
        }
        bm_fin_var_desc vd = {.n_scen = 512u,
                              .n_assets = M,
                              .alpha = 0.95f,
                              .seed = 200u + a->tid,
                              .flags = BM_FIN_VAR_ANTITHETIC};

        for (int rep = 0; rep < 3; rep++) {
            bm_gpu_fin *c = (rep & 1) ? a->hetero_ctx : a->gpu_ctx;
            if (bm_gpu_fin_bsm_greeks_f32(
                    c, &bd, (__bridge void *)b_s, (__bridge void *)b_k,
                    (__bridge void *)b_r, NULL, (__bridge void *)b_v,
                    (__bridge void *)b_t, NULL, (__bridge void *)b_out, NULL,
                    NULL) != BM_OK) {
                a->err = 1;
                break;
            }
            if (bm_gpu_fin_implied_vol_f32(
                    c, &ivd, (__bridge void *)b_out, (__bridge void *)b_s,
                    (__bridge void *)b_k, (__bridge void *)b_r, NULL,
                    (__bridge void *)b_t, NULL, (__bridge void *)b_iv, NULL,
                    NULL, NULL) != BM_OK) {
                a->err = 2;
                break;
            }
            if (bm_gpu_fin_pde_1d_f32(c, &pd, (__bridge void *)b_pc,
                                      (__bridge void *)b_pp, NULL, NULL, NULL,
                                      NULL) != BM_OK) {
                a->err = 3;
                break;
            }
            if (bm_gpu_fin_heston_adi_f32(c, &hd, (__bridge void *)b_hc,
                                          (__bridge void *)b_hp, NULL,
                                          NULL) != BM_OK) {
                a->err = 4;
                break;
            }
            if (bm_gpu_fin_lsm_american_f32(a->gpu_ctx, &ld,
                                            (__bridge void *)b_ls, NULL,
                                            NULL) != BM_OK) {
                a->err = 5;
                break;
            }
            if (bm_gpu_fin_portfolio_var_f32(
                    c, &vd, (__bridge void *)b_vl, NULL, (__bridge void *)b_vd,
                    NULL, NULL, NULL, (__bridge void *)b_vs, NULL,
                    NULL) != BM_OK) {
                a->err = 6;
                break;
            }
            // Also exercise composable _encode on shared gpu_ctx concurrently
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            if (bm_gpu_fin_lsm_american_f32_encode(
                    a->gpu_ctx, (__bridge void *)cb, &ld,
                    (__bridge void *)b_ls, 0u) != BM_OK ||
                bm_gpu_fin_portfolio_var_f32_encode(
                    a->gpu_ctx, (__bridge void *)cb, &vd,
                    (__bridge void *)b_vl, 0u, NULL, 0u, (__bridge void *)b_vd,
                    0u, NULL, 0u, NULL, 0u, NULL, 0u, (__bridge void *)b_vs,
                    0u) != BM_OK) {
                a->err = 7;
                break;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                a->err = 8;
                break;
            }
        }
    }
    return NULL;
}

static void test_gpu_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                 bm_gpu_fin *gpu_ctx, bm_gpu_fin *hetero_ctx)
{
    pthread_t th[4];
    gpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].dev = dev;
        args[i].q = q;
        args[i].gpu_ctx = gpu_ctx;
        args[i].hetero_ctx = hetero_ctx;
        args[i].tid = i;
        args[i].err = 0;
        CHECK(pthread_create(&th[i], NULL, gpu_tsan_worker, &args[i]) == 0,
              "pthread_create gpu");
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].err == 0, "gpu tsan worker %u err=%d", i, args[i].err);
    }
}

static void run_hw_suite(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        CHECK(dev != nil, "Metal device available");
        if (dev == nil) {
            return;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil, "Metal command queue available");
        if (q == nil) {
            return;
        }
        char msg[256] = {0};
        bm_gpu_fin *gpu_ctx = NULL, *auto_ctx = NULL, *cpu_ctx = NULL,
                   *hetero_ctx = NULL;
        CHECK(bm_gpu_fin_create((__bridge void *)dev, (__bridge void *)q,
                                BM_FIN_GPU, &gpu_ctx, msg, sizeof msg) == BM_OK,
              "create gpu_ctx: %s", msg);
        CHECK(bm_gpu_fin_create((__bridge void *)dev, (__bridge void *)q,
                                BM_FIN_AUTO, &auto_ctx, msg,
                                sizeof msg) == BM_OK,
              "create auto_ctx: %s", msg);
        CHECK(bm_gpu_fin_create((__bridge void *)dev, (__bridge void *)q,
                                BM_FIN_CPU, &cpu_ctx, msg, sizeof msg) == BM_OK,
              "create cpu_ctx: %s", msg);
        CHECK(bm_gpu_fin_create((__bridge void *)dev, (__bridge void *)q,
                                BM_FIN_HETERO, &hetero_ctx, msg,
                                sizeof msg) == BM_OK,
              "create hetero_ctx: %s", msg);

        if (gpu_ctx && auto_ctx && cpu_ctx && hetero_ctx) {
            test_gpu_all_pillars(dev, q, gpu_ctx);
            test_private_buffer_matrix(dev, q, gpu_ctx, auto_ctx, cpu_ctx,
                                       hetero_ctx);
            test_hetero_extreme_splits(dev, hetero_ctx);
            test_single_cb_encode_canaries(dev, q, gpu_ctx);
            test_gpu_tsan_stress(dev, q, gpu_ctx, hetero_ctx);
        }

        bm_gpu_fin_free(gpu_ctx);
        bm_gpu_fin_free(auto_ctx);
        bm_gpu_fin_free(cpu_ctx);
        bm_gpu_fin_free(hetero_ctx);
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        run_hw_suite();
    } else {
        test_validation_cpu();
        test_bsm_and_iv_cpu();
        test_pde1d_cpu();
        test_heston_cpu();
        test_lsm_cpu();
        test_var_cpu();
        test_cpu_tsan_stress();
    }
    if (g_failed) {
        fprintf(stderr, "test_fin FAILED\n");
        return 1;
    }
    printf("test_fin%s OK\n",
           (argc > 1 && strcmp(argv[1], "hw") == 0) ? " hw" : "");
    return 0;
}
