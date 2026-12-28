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

#include <baremetal/astro.h>
#include <baremetal/timing.h>

// Hidden CPU engines from src/cpu_astro.c: item ranges for the unified-memory
// split, and the Gauss-Legendre rule shared with the GPU collision
// probability.
__attribute__((visibility("hidden"))) bm_status
bm_cpu_astro_kepler_range_f32(const bm_astro_kepler_desc *desc,
                              const float *state_in, const float *dt,
                              float *state_out, float *stm_out, uint32_t start,
                              uint32_t end, uint32_t threads, double *stats);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_astro_propagate_range_f32(const bm_astro_propagate_desc *desc,
                                 const float *state_in, const float *bc,
                                 float *state_out, uint32_t start,
                                 uint32_t end, uint32_t threads,
                                 double *stats);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_astro_lambert_range_f32(const bm_astro_lambert_desc *desc,
                               const float *r1, const float *r2,
                               const float *tof, float *v1_out, float *v2_out,
                               uint32_t start, uint32_t end, uint32_t threads,
                               double *stats);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_astro_batch_od_range_f32(const bm_astro_od_desc *desc,
                                const float *x0_guess, const float *obs,
                                const float *stations, float *x0_out,
                                float *cov_out, float *stats_out,
                                uint32_t start, uint32_t end, uint32_t threads,
                                double *stats);

__attribute__((visibility("hidden"))) void
bm_astro_gauss_legendre64(const double **nodes, const double **weights);

#define ASTRO_SPIN_TIMEOUT_NS 60000000000ull
#define ASTRO_HETERO_CAL_CALLS 16u
#define ASTRO_HETERO_RATE_WEIGHT 0.25
#define ASTRO_HETERO_SNAP_RATIO 1.35
#define ASTRO_HETERO_OH_CAP_NS 250000ull
#define ASTRO_HETERO_MIN_FRAC 0.10
#define ASTRO_HETERO_MAX_FRAC 0.92
#define ASTRO_HETERO_HYSTERESIS 0.015
#define ASTRO_HETERO_WALL_WEIGHT 0.25
#define ASTRO_HETERO_SPLIT_GAIN 1.15
#define ASTRO_HETERO_SOLO_PROBE 16u
#define ASTRO_AUTO_MIN_GPU_WORK 2000000ull
// AUTO hands a call to the GPU once the work in it is worth more than one GPU
// call's own start-up cost. Every GPU call pays a fixed 105-124 us submit and
// wait (measured flat from 8 to 65536 items), so the threshold is a single work
// count, not a count per dispatch: the propagation step loop runs inside one
// kernel, one thread per item, which is also why n_steps stays in the work.
//
// The count is per operation because call_item_work's units are not
// commensurate: one propagate item-step (320 units with J2 and RK4) costs ~1.5 ns
// of CPU where one kepler item (400 units) costs ~6.2 ns, so the 2e6 that is
// right for nothing else put a 100-step propagation's crossing at n = 63
// (measured 531). Only propagate moves.
//
// Kepler keeps the shared constant. Its quiet-load crossing is n = 15,000 and
// the CPU wins 3x there, but from n = 5,000 up the GPU wins back 2.4-3.7x as soon
// as the cores are busy (12 spinners: 273-446 us on a one-thread CPU arm against
// 98-248 us on the GPU, and 690 us against 176 us pooled), so no static kepler
// cut holds both regimes and none of its rows moves.
#define ASTRO_AUTO_KEPLER_MIN_WORK ASTRO_AUTO_MIN_GPU_WORK
// Propagate also pays a per-step latency on the GPU that does not shrink with n
// (a 128-item, 100-step call costs the same as a 1000-item one), which the CPU
// does not pay: 0.6-3.3 us per step on top of the submit cost, so every step
// moves the crossing to smaller n.
//
// The cut is set from the crossing measured with every core busy, not the quiet
// one: a 100-step propagation at n = 512 costs 629 us on the CPU against 353 us
// on the GPU there (n = 128 is 154 against 347, n = 256 312 against 352), and a
// 1000-step one at n = 128 costs 1552 against 874. The step term therefore
// starts at two steps, not one: 2e6 + 2.2e4 * (n_steps - 1) keeps n <= 128 at
// 100 steps and n = 8 at 1000 steps - the rows that win in both regimes - and
// leaves every one-step row exactly where main had it, which a flat `+ B *
// n_steps` cannot do: it would move the n = 6,300 one-step row onto the CPU,
// where it costs 134 us against the GPU's 102 us under load.
#define ASTRO_AUTO_PROP_MIN_WORK 2000000.0
#define ASTRO_AUTO_PROP_STEP_WORK 22000.0
// The CPU arm runs on one thread for the rows AUTO now moves, i.e. for work at or
// above the shared cut of the base commit (271494f: `work < 2e6 -> CPU`). A
// single-threaded CPU arm moves 1.0-1.1x when every core is busy with other
// work, where the pooled one collapses 17-151x (10wh-tomoac §7, 10wh-magmol §3).
// Below that cut the route is main's already, so the caller's thread count is
// kept and the call is the old code path unchanged.
#define ASTRO_AUTO_ONE_THREAD_WORK ASTRO_AUTO_MIN_GPU_WORK
#define ASTRO_TG 256u
#define ASTRO_PROP_TG 64u
#define ASTRO_OD_TG 128u
#define ASTRO_CONJ_PT 8u
#define ASTRO_ERR_NF 1u
#define ASTRO_ERR_RANGE 2u

// Runtime-compiled Metal source (MTLMathModeSafe).
static const char *const k_astro_msl =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "constant uint AS_NF = 1u;\n"
    "constant uint AS_RANGE = 2u;\n"
    "constant float AS_PI = 3.14159265358979f;\n"
    "constant float AS_TWO_PI = 6.28318530717959f;\n"
    "constant uint CONJ_PT = 8u;\n"
    "constant uint CONJ_KC = 64u;\n"
    "constant uint CONJ_TG = 256u;\n"
    "constant uint CONJ_SORT = 1024u;\n"
    "\n"
    "struct AstroState {\n"
    "    atomic_uint err;\n"
    "    atomic_uint cnt_lo;\n"
    "    atomic_uint cnt_hi;\n"
    "    atomic_uint cnt2;\n"
    "    atomic_uint mx0;\n"
    "    atomic_uint mx1;\n"
    "    atomic_uint mx2;\n"
    "    atomic_uint mx3;\n"
    "    atomic_uint mn0;\n"
    "    atomic_uint mn1;\n"
    "    atomic_uint pad0;\n"
    "    atomic_uint pad1;\n"
    "};\n"
    "\n"
    "struct PKep {\n"
    "    uint n, stm, stats, pad0;\n"
    "    float mu, sqmu, pad1, pad2;\n"
    "};\n"
    "\n"
    "struct PProp {\n"
    "    uint n, n_steps, rk4, flags;\n"
    "    uint stats, pad0, pad1, pad2;\n"
    "    float dt, mu, r_eq, j2, j3, j4, c22, s22;\n"
    "    float omega, rho0, h0, inv_h, min_r, th_base, th_step_hi, th_step_lo;\n"
    "    float f22, t_end, pad3, pad4;\n"
    "};\n"
    "\n"
    "struct PLam {\n"
    "    uint n, revs, flags, stats;\n"
    "    float mu, pad0, pad1, pad2;\n"
    "};\n"
    "\n"
    "struct PConj {\n"
    "    uint np, nc, n_obj, k;\n"
    "    uint cap, has_psig, has_csig, stats;\n"
    "    float mu, sqmu, dtk, thr, hbr, sigma, pad0, pad1;\n"
    "};\n"
    "\n"
    "struct POd {\n"
    "    uint n_batch, n_obs, n_st, max_iter;\n"
    "    uint types, has_cov, has_stats, stats;\n"
    "    float mu, omega, theta0, sig_r, sig_rr, sig_ang, lambda0, tol;\n"
    "};\n"
    "\n"
    "struct PSum {\n"
    "    uint op, pad0, pad1, pad2;\n"
    "};\n"
    "\n"
    "inline void st_err(device AstroState *st, uint e)\n"
    "{\n"
    "    uint m = simd_or(e);\n"
    "    if (simd_is_first() && m != 0u) {\n"
    "        atomic_fetch_or_explicit(&st->err, m, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "inline void st_max(device atomic_uint *a, float v)\n"
    "{\n"
    "    float m = simd_max(v);\n"
    "    if (simd_is_first() && m > 0.0f) {\n"
    "        atomic_fetch_max_explicit(a, as_type<uint>(m), memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "inline void st_min(device atomic_uint *a, float v)\n"
    "{\n"
    "    float m = simd_min(v);\n"
    "    if (simd_is_first() && m < INFINITY) {\n"
    "        atomic_fetch_min_explicit(a, as_type<uint>(max(m, 0.0f)), memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "inline float norm3_safe(float3 v)\n"
    "{\n"
    "    float a = max(max(fabs(v.x), fabs(v.y)), fabs(v.z));\n"
    "    if (!(a > 0.0f)) return 0.0f;\n"
    "    if (!isfinite(a)) return a;\n"
    "    float3 s = v / a;\n"
    "    return a * sqrt(dot(s, s));\n"
    "}\n"
    "\n"
    "inline void st_count(device AstroState *st, uint v)\n"
    "{\n"
    "    uint s = simd_sum(v);\n"
    "    if (simd_is_first() && s != 0u) {\n"
    "        uint old = atomic_fetch_add_explicit(&st->cnt_lo, s,\n"
    "                                             memory_order_relaxed);\n"
    "        if (old + s < old) {\n"
    "            atomic_fetch_add_explicit(&st->cnt_hi, 1u, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void astro_init(device uint *st [[buffer(0)]],\n"
    "                       uint tid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (tid < 12u) st[tid] = (tid == 8u || tid == 9u) ? 0x7F800000u : 0u;\n"
    "}\n"
    "\n"
    "kernel void astro_zero_u32(device uint *p [[buffer(0)]],\n"
    "                           constant uint &n [[buffer(1)]],\n"
    "                           uint tid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (tid < n) p[tid] = 0u;\n"
    "}\n"
    "\n"
    "kernel void astro_summary(device AstroState *st [[buffer(0)]],\n"
    "                          device float *out [[buffer(1)]],\n"
    "                          constant PSum &p [[buffer(2)]],\n"
    "                          uint tid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (tid != 0u) return;\n"
    "    uint e = atomic_load_explicit(&st->err, memory_order_relaxed);\n"
    "    float code = (e & AS_NF) != 0u ? 1.0f\n"
    "                                   : ((e & AS_RANGE) != 0u ? 2.0f : 0.0f);\n"
    "    float x0 = as_type<float>(atomic_load_explicit(&st->mx0, memory_order_relaxed));\n"
    "    float x1 = as_type<float>(atomic_load_explicit(&st->mx1, memory_order_relaxed));\n"
    "    float x2 = as_type<float>(atomic_load_explicit(&st->mx2, memory_order_relaxed));\n"
    "    float n0 = as_type<float>(atomic_load_explicit(&st->mn0, memory_order_relaxed));\n"
    "    float lo = (float)atomic_load_explicit(&st->cnt_lo, memory_order_relaxed);\n"
    "    float hi = (float)atomic_load_explicit(&st->cnt_hi, memory_order_relaxed);\n"
    "    float cnt = fma(hi, 4294967296.0f, lo);\n"
    "    float3 o;\n"
    "    if (p.op == 0u) {\n"
    "        o = float3(x0, x1, x2);\n"
    "    } else if (p.op == 1u) {\n"
    "        o = float3(x0, x1, n0);\n"
    "    } else if (p.op == 3u) {\n"
    "        o = float3(cnt, n0, x0);\n"
    "    } else {\n"
    "        o = float3(x0, x1, cnt);\n"
    "    }\n"
    "    out[0] = o.x;\n"
    "    out[1] = o.y;\n"
    "    out[2] = o.z;\n"
    "    out[3] = code;\n"
    "}\n"
    "\n"
    "// ---------------------------------------------------------------------------\n"
    "// Universal-variable two-body solution\n"
    "// ---------------------------------------------------------------------------\n"
    "\n"
    "inline float2 stumpff23(float z)\n"
    "{\n"
    "    float c2, c3;\n"
    "    if (fabs(z) < 1.0f) {\n"
    "        c2 = 0.5f + z * (-4.16666667e-2f + z * (1.38888889e-3f +\n"
    "             z * (-2.48015873e-5f + z * (2.75573192e-7f +\n"
    "             z * (-2.08767570e-9f + z * 1.14707456e-11f)))));\n"
    "        c3 = 1.66666667e-1f + z * (-8.33333333e-3f + z * (1.98412698e-4f +\n"
    "             z * (-2.75573192e-6f + z * (2.50521084e-8f +\n"
    "             z * (-1.60590438e-10f + z * 7.64716373e-13f)))));\n"
    "    } else if (z > 0.0f) {\n"
    "        float s = sqrt(z);\n"
    "        float h = sin(0.5f * s);\n"
    "        c2 = 2.0f * h * h / z;\n"
    "        c3 = (s - sin(s)) / (z * s);\n"
    "    } else {\n"
    "        float s = sqrt(-z);\n"
    "        float h = sinh(0.5f * s);\n"
    "        c2 = -2.0f * h * h / z;\n"
    "        c3 = (sinh(s) - s) / (-z * s);\n"
    "    }\n"
    "    return float2(c2, c3);\n"
    "}\n"
    "\n"
    "inline float2 stumpff45(float z, float2 c23)\n"
    "{\n"
    "    if (fabs(z) < 1.0f) {\n"
    "        float c4 = 4.16666667e-2f + z * (-1.38888889e-3f + z * (2.48015873e-5f +\n"
    "                   z * (-2.75573192e-7f + z * (2.08767570e-9f +\n"
    "                   z * (-1.14707456e-11f + z * 4.77947733e-14f)))));\n"
    "        float c5 = 8.33333333e-3f + z * (-1.98412698e-4f + z * (2.75573192e-6f +\n"
    "                   z * (-2.50521084e-8f + z * (1.60590438e-10f +\n"
    "                   z * (-7.64716373e-13f + z * 2.81145725e-15f)))));\n"
    "        return float2(c4, c5);\n"
    "    }\n"
    "    return float2((0.5f - c23.x) / z, (1.0f / 6.0f - c23.y) / z);\n"
    "}\n"
    "\n"
    "struct KepSol {\n"
    "    float r0, sig0, alpha, sqmu, chi, kper, u0, u1, u2, u3, r;\n"
    "    uint it;\n"
    "};\n"
    "\n"
    "inline uint kep_solve(float3 r, float3 v, float dt, float mu, float sqmu,\n"
    "                      thread KepSol &k)\n"
    "{\n"
    "    float r0 = sqrt(dot(r, r));\n"
    "    if (!(r0 > 0.0f) || !isfinite(r0)) return AS_RANGE;\n"
    "    float v2 = dot(v, v);\n"
    "    float rv = dot(r, v);\n"
    "    float sig0 = rv / sqmu;\n"
    "    float alpha = fma(-r0, v2, 2.0f * mu) / (r0 * mu);\n"
    "    float ar = alpha * r0;\n"
    "    float dtr = dt;\n"
    "    float kper = 0.0f;\n"
    "    if (ar > 1e-6f) {\n"
    "        float per = AS_TWO_PI / (sqmu * alpha * sqrt(alpha));\n"
    "        kper = rint(dt / per);\n"
    "        dtr = fma(-kper, per, dt);\n"
    "    }\n"
    "    float chi;\n"
    "    if (ar > 1e-6f) {\n"
    "        chi = sqmu * alpha * dtr;\n"
    "    } else if (ar < -1e-6f) {\n"
    "        float a = 1.0f / alpha;\n"
    "        float sg = dtr >= 0.0f ? 1.0f : -1.0f;\n"
    "        float den = rv + sg * sqrt(-mu * a) * (1.0f - ar);\n"
    "        float arg = (-2.0f * mu * alpha * dtr) / den;\n"
    "        chi = (isfinite(arg) && arg > 0.0f) ? sg * sqrt(-a) * log(arg)\n"
    "                                             : sqmu * dtr / r0;\n"
    "    } else {\n"
    "        chi = sqmu * dtr / r0;\n"
    "    }\n"
    "    const float target = sqmu * dtr;\n"
    "    const float oma = 1.0f - ar;\n"
    "    bool conv = false;\n"
    "    uint it = 0u;\n"
    "    for (; it < 40u; it++) {\n"
    "        float z = alpha * chi * chi;\n"
    "        if (!(z > -7000.0f)) return AS_RANGE;\n"
    "        float2 c = stumpff23(z);\n"
    "        float x2 = chi * chi;\n"
    "        float u2 = x2 * c.x;\n"
    "        float u3 = x2 * chi * c.y;\n"
    "        float u1 = chi - alpha * u3;\n"
    "        float u0 = 1.0f - alpha * u2;\n"
    "        float F = r0 * u1 + sig0 * u2 + u3 - target;\n"
    "        float Fp = r0 * u0 + sig0 * u1 + u2;\n"
    "        float Fpp = sig0 * u0 + oma * u1;\n"
    "        float disc = fabs(16.0f * Fp * Fp - 20.0f * F * Fpp);\n"
    "        float den = Fp + copysign(sqrt(disc), Fp);\n"
    "        if (!isfinite(den) || den == 0.0f) return AS_RANGE;\n"
    "        float d = 5.0f * F / den;\n"
    "        chi -= d;\n"
    "        if (!isfinite(chi)) return AS_RANGE;\n"
    "        if (fabs(d) <= 1e-5f * fabs(chi) || fabs(d) < 1e-30f) {\n"
    "            conv = true;\n"
    "            it++;\n"
    "            break;\n"
    "        }\n"
    "    }\n"
    "    float z = alpha * chi * chi;\n"
    "    if (!(z > -7000.0f)) return AS_RANGE;\n"
    "    float2 c = stumpff23(z);\n"
    "    float x2 = chi * chi;\n"
    "    k.u2 = x2 * c.x;\n"
    "    k.u3 = x2 * chi * c.y;\n"
    "    k.u1 = chi - alpha * k.u3;\n"
    "    k.u0 = 1.0f - alpha * k.u2;\n"
    "    if (!conv) {\n"
    "        float F = r0 * k.u1 + sig0 * k.u2 + k.u3 - target;\n"
    "        if (!(fabs(F) <= 1e-5f * (fabs(target) + r0 * fabs(chi)) + 1e-30f)) {\n"
    "            return AS_RANGE;\n"
    "        }\n"
    "    }\n"
    "    k.r = r0 * k.u0 + sig0 * k.u1 + k.u2;\n"
    "    if (!(k.r > 0.0f) || !isfinite(k.r)) return AS_RANGE;\n"
    "    k.r0 = r0;\n"
    "    k.sig0 = sig0;\n"
    "    k.alpha = alpha;\n"
    "    k.sqmu = sqmu;\n"
    "    k.chi = chi;\n"
    "    k.kper = kper;\n"
    "    k.it = it;\n"
    "    return 0u;\n"
    "}\n"
    "\n"
    "struct KepFG {\n"
    "    float f, g, fd, gd;\n"
    "};\n"
    "\n"
    "inline KepFG kep_coeffs(thread const KepSol &k)\n"
    "{\n"
    "    KepFG c;\n"
    "    c.f = 1.0f - k.u2 / k.r0;\n"
    "    c.g = (k.r0 * k.u1 + k.sig0 * k.u2) / k.sqmu;\n"
    "    c.fd = -k.sqmu * k.u1 / (k.r * k.r0);\n"
    "    c.gd = 1.0f - k.u2 / k.r;\n"
    "    return c;\n"
    "}\n"
    "\n"
    "struct KepGrad {\n"
    "    float f[6];\n"
    "    float g[6];\n"
    "    float fd[6];\n"
    "    float gd[6];\n"
    "};\n"
    "\n"
    "// Gradients of f, g, fdot, gdot with respect to (r0, v0) through the\n"
    "// implicit universal anomaly; elliptic chi of the full span adds the whole\n"
    "// periods removed before the solve.\n"
    "inline void kep_grad(float3 r, float3 v, float mu, thread const KepSol &k,\n"
    "                     float cfd, thread KepGrad &gr)\n"
    "{\n"
    "    const float r0 = k.r0, al = k.alpha, sqmu = k.sqmu, sig0 = k.sig0;\n"
    "    float chi = k.chi;\n"
    "    if (k.kper != 0.0f) chi += k.kper * AS_TWO_PI / sqrt(al);\n"
    "    float z = al * chi * chi;\n"
    "    float2 c23 = stumpff23(z);\n"
    "    float2 c45 = stumpff45(z, c23);\n"
    "    float x2 = chi * chi;\n"
    "    float u2 = x2 * c23.x, u3 = x2 * chi * c23.y;\n"
    "    float u4 = x2 * x2 * c45.x, u5 = x2 * x2 * chi * c45.y;\n"
    "    float u1 = chi - al * u3, u0 = 1.0f - al * u2;\n"
    "    float rr = r0 * u0 + sig0 * u1 + u2;\n"
    "    float du1a = 0.5f * (u3 - chi * u2);\n"
    "    float du2a = 0.5f * (2.0f * u4 - chi * u3);\n"
    "    float du3a = 0.5f * (3.0f * u5 - chi * u4);\n"
    "    float ka = r0 * du1a + sig0 * du2a + du3a;\n"
    "    float r03 = r0 * r0 * r0;\n"
    "    float g_r0[6] = {r.x / r0, r.y / r0, r.z / r0, 0.0f, 0.0f, 0.0f};\n"
    "    float g_sig[6] = {v.x / sqmu, v.y / sqmu, v.z / sqmu,\n"
    "                      r.x / sqmu, r.y / sqmu, r.z / sqmu};\n"
    "    float g_al[6] = {-2.0f * r.x / r03, -2.0f * r.y / r03, -2.0f * r.z / r03,\n"
    "                     -2.0f * v.x / mu, -2.0f * v.y / mu, -2.0f * v.z / mu};\n"
    "    const float oar = 1.0f - al * r0;\n"
    "    for (uint j = 0u; j < 6u; j++) {\n"
    "        float gchi = -(u1 * g_r0[j] + u2 * g_sig[j] + ka * g_al[j]) / rr;\n"
    "        float gu1 = u0 * gchi + du1a * g_al[j];\n"
    "        float gu2 = u1 * gchi + du2a * g_al[j];\n"
    "        float grr = g_r0[j] + u1 * g_sig[j] + sig0 * gu1 + oar * gu2 -\n"
    "                    u2 * (r0 * g_al[j] + al * g_r0[j]);\n"
    "        gr.f[j] = -gu2 / r0 + (u2 / (r0 * r0)) * g_r0[j];\n"
    "        gr.g[j] = (u1 * g_r0[j] + r0 * gu1 + u2 * g_sig[j] + sig0 * gu2) / sqmu;\n"
    "        gr.fd[j] = -sqmu / (rr * r0) * gu1 - cfd * (grr / rr + g_r0[j] / r0);\n"
    "        gr.gd[j] = -gu2 / rr + (u2 / (rr * rr)) * grr;\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---------------------------------------------------------------------------\n"
    "// Kepler\n"
    "// ---------------------------------------------------------------------------\n"
    "\n"
    "kernel void astro_kepler(device const packed_float3 *xin [[buffer(0)]],\n"
    "                         device const float *dt [[buffer(1)]],\n"
    "                         device packed_float3 *xout [[buffer(2)]],\n"
    "                         device float *stm [[buffer(3)]],\n"
    "                         device AstroState *st [[buffer(4)]],\n"
    "                         constant PKep &p [[buffer(5)]],\n"
    "                         uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint err = 0u;\n"
    "    float lag = 0.0f, de = 0.0f, dh = 0.0f, itf = 0.0f;\n"
    "    if (gid < p.n) {\n"
    "        float3 r = float3(xin[2u * gid]);\n"
    "        float3 v = float3(xin[2u * gid + 1u]);\n"
    "        float t = dt[gid];\n"
    "        float3 ro = float3(0.0f), vo = float3(0.0f);\n"
    "        if (!isfinite(t) || any(!isfinite(r)) || any(!isfinite(v))) {\n"
    "            err = AS_NF;\n"
    "        } else {\n"
    "            KepSol k;\n"
    "            err = kep_solve(r, v, t, p.mu, p.sqmu, k);\n"
    "            if (err == 0u) {\n"
    "                KepFG c = kep_coeffs(k);\n"
    "                ro = c.f * r + c.g * v;\n"
    "                vo = c.fd * r + c.gd * v;\n"
    "                if (any(!isfinite(ro)) || any(!isfinite(vo))) err = AS_NF;\n"
    "                if (err == 0u && p.stm != 0u) {\n"
    "                    KepGrad gr;\n"
    "                    kep_grad(r, v, p.mu, k, c.fd, gr);\n"
    "                    device float *m = stm + (size_t)gid * 36u;\n"
    "                    for (uint i = 0u; i < 3u; i++) {\n"
    "                        for (uint j = 0u; j < 6u; j++) {\n"
    "                            float br = j < 3u ? (j == i ? c.f : 0.0f)\n"
    "                                              : (j - 3u == i ? c.g : 0.0f);\n"
    "                            float bv = j < 3u ? (j == i ? c.fd : 0.0f)\n"
    "                                              : (j - 3u == i ? c.gd : 0.0f);\n"
    "                            float a = br + r[i] * gr.f[j] + v[i] * gr.g[j];\n"
    "                            float b = bv + r[i] * gr.fd[j] + v[i] * gr.gd[j];\n"
    "                            if (!isfinite(a) || !isfinite(b)) err = AS_NF;\n"
    "                            m[i * 6u + j] = a;\n"
    "                            m[(i + 3u) * 6u + j] = b;\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "                if (err == 0u && p.stats != 0u) {\n"
    "                    float r1 = sqrt(dot(ro, ro));\n"
    "                    float e0 = 0.5f * dot(v, v) - p.mu / k.r0;\n"
    "                    float e1 = 0.5f * dot(vo, vo) - p.mu / r1;\n"
    "                    float3 h0 = cross(r, v), h1 = cross(ro, vo);\n"
    "                    float hn = norm3_safe(h0);\n"
    "                    lag = fabs(c.f * c.gd - c.fd * c.g - 1.0f);\n"
    "                    de = fabs(e1 - e0) / max(fabs(e0), FLT_MIN);\n"
    "                    dh = hn > 0.0f ? norm3_safe(h1 - h0) / hn : 0.0f;\n"
    "                    itf = (float)k.it;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        if (err != 0u) {\n"
    "            ro = float3(0.0f);\n"
    "            vo = float3(0.0f);\n"
    "            if (p.stm != 0u) {\n"
    "                device float *m = stm + (size_t)gid * 36u;\n"
    "                for (uint i = 0u; i < 36u; i++) m[i] = 0.0f;\n"
    "            }\n"
    "        }\n"
    "        xout[2u * gid] = packed_float3(ro);\n"
    "        xout[2u * gid + 1u] = packed_float3(vo);\n"
    "    }\n"
    "    st_err(st, err);\n"
    "    if (p.stats != 0u) {\n"
    "        st_max(&st->mx0, lag);\n"
    "        st_max(&st->mx1, de);\n"
    "        st_max(&st->mx2, itf);\n"
    "        st_max(&st->mx3, dh);\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---------------------------------------------------------------------------\n"
    "// Gravity-field propagation (compensated hi + lo state)\n"
    "// ---------------------------------------------------------------------------\n"
    "\n"
    "inline void cadd(thread float3 &hi, thread float3 &lo, float3 inc)\n"
    "{\n"
    "    float3 s = hi + inc;\n"
    "    float3 bp = s - hi;\n"
    "    float3 e = (hi - (s - bp)) + (inc - bp);\n"
    "    float3 t = lo + e;\n"
    "    float3 nh = s + t;\n"
    "    lo = t - (nh - s);\n"
    "    hi = nh;\n"
    "}\n"
    "\n"
    "inline float2 body_cs(constant PProp &p, float s, float c)\n"
    "{\n"
    "    float ph = s * p.th_step_hi;\n"
    "    float pe = fma(s, p.th_step_hi, -ph);\n"
    "    float fr = ph - rint(ph);\n"
    "    float t = fr + (pe + s * p.th_step_lo + c * p.th_step_hi + p.th_base);\n"
    "    t -= rint(t);\n"
    "    return float2(cospi(2.0f * t), sinpi(2.0f * t));\n"
    "}\n"
    "\n"
    "inline float3 prop_accel(constant PProp &p, float3 r, float3 v, float2 cs,\n"
    "                         float bc, thread float &rmin)\n"
    "{\n"
    "    float rr = dot(r, r);\n"
    "    float rn = sqrt(rr);\n"
    "    float ir = 1.0f / rn;\n"
    "    float ir2 = ir * ir;\n"
    "    float m = p.mu * ir2;\n"
    "    float3 a = -(m * ir) * r;\n"
    "    if ((p.flags & 1u) != 0u) {\n"
    "        float u = r.z * ir, u2 = u * u;\n"
    "        float q = p.r_eq * ir, q2 = q * q, q3 = q2 * q, q4 = q2 * q2;\n"
    "        float p2 = 1.5f * u2 - 0.5f;\n"
    "        float dp2 = 3.0f * u;\n"
    "        float p3 = u * (2.5f * u2 - 1.5f);\n"
    "        float dp3 = 7.5f * u2 - 1.5f;\n"
    "        float p4 = (4.375f * u2 - 3.75f) * u2 + 0.375f;\n"
    "        float dp4 = u * (17.5f * u2 - 7.5f);\n"
    "        float t2 = p.j2 * q2, t3 = p.j3 * q3, t4 = p.j4 * q4;\n"
    "        float A = t2 * (3.0f * p2 + u * dp2) + t3 * (4.0f * p3 + u * dp3) +\n"
    "                  t4 * (5.0f * p4 + u * dp4);\n"
    "        float B = t2 * dp2 + t3 * dp3 + t4 * dp4;\n"
    "        a += (m * A * ir) * r;\n"
    "        a.z -= m * B;\n"
    "    }\n"
    "    if ((p.flags & 2u) != 0u) {\n"
    "        float xb = cs.x * r.x + cs.y * r.y;\n"
    "        float yb = cs.x * r.y - cs.y * r.x;\n"
    "        float Q = p.c22 * (xb * xb - yb * yb) + 2.0f * p.s22 * xb * yb;\n"
    "        float gx = 2.0f * (p.c22 * xb + p.s22 * yb);\n"
    "        float gy = 2.0f * (p.s22 * xb - p.c22 * yb);\n"
    "        float ir5 = ir2 * ir2 * ir;\n"
    "        float f = p.f22 * ir5;\n"
    "        float f5 = 5.0f * f * Q * ir2;\n"
    "        float abx = f * gx - f5 * xb;\n"
    "        float aby = f * gy - f5 * yb;\n"
    "        a.x += cs.x * abx - cs.y * aby;\n"
    "        a.y += cs.y * abx + cs.x * aby;\n"
    "        a.z -= f5 * r.z;\n"
    "    }\n"
    "    if ((p.flags & 4u) != 0u) {\n"
    "        float3 w = float3(v.x + p.omega * r.y, v.y - p.omega * r.x, v.z);\n"
    "        float wn = sqrt(dot(w, w));\n"
    "        float h = rn - p.r_eq - p.h0;\n"
    "        float rho = p.rho0 * exp(-(h * p.inv_h));\n"
    "        a += (-0.5f * bc * rho * wn) * w;\n"
    "    }\n"
    "    rmin = min(rmin, rn);\n"
    "    return a;\n"
    "}\n"
    "\n"
    "inline float prop_energy(constant PProp &p, float3 r, float3 v, float2 cs)\n"
    "{\n"
    "    float rr = dot(r, r);\n"
    "    float rn = sqrt(rr);\n"
    "    float u = r.z / rn, u2 = u * u, q = p.r_eq / rn;\n"
    "    float p2 = 1.5f * u2 - 0.5f, p3 = u * (2.5f * u2 - 1.5f);\n"
    "    float p4 = (4.375f * u2 - 3.75f) * u2 + 0.375f;\n"
    "    float zon = p.j2 * q * q * p2 + p.j3 * q * q * q * p3 +\n"
    "                p.j4 * q * q * q * q * p4;\n"
    "    float phi = p.mu / rn * (1.0f - zon);\n"
    "    if ((p.flags & 2u) != 0u) {\n"
    "        float xb = cs.x * r.x + cs.y * r.y;\n"
    "        float yb = cs.x * r.y - cs.y * r.x;\n"
    "        float Q = p.c22 * (xb * xb - yb * yb) + 2.0f * p.s22 * xb * yb;\n"
    "        phi += p.f22 * Q / (rr * rr * rn);\n"
    "    }\n"
    "    float hz = r.x * v.y - r.y * v.x;\n"
    "    return 0.5f * dot(v, v) - phi - p.omega * hz;\n"
    "}\n"
    "\n"
    "kernel void astro_propagate(device const packed_float3 *xin [[buffer(0)]],\n"
    "                            device const float *bcb [[buffer(1)]],\n"
    "                            device packed_float3 *xout [[buffer(2)]],\n"
    "                            device AstroState *st [[buffer(3)]],\n"
    "                            constant PProp &p [[buffer(4)]],\n"
    "                            uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint err = 0u;\n"
    "    float de = 0.0f, dhz = 0.0f, rmin_out = INFINITY;\n"
    "    if (gid < p.n) {\n"
    "        const float3 r0 = float3(xin[2u * gid]);\n"
    "        const float3 v0 = float3(xin[2u * gid + 1u]);\n"
    "        const float bc = (p.flags & 4u) != 0u ? bcb[gid] : 0.0f;\n"
    "        float3 rh = r0, rl = float3(0.0f), vh = v0, vl = float3(0.0f);\n"
    "        float rmin = INFINITY;\n"
    "        const float dt = p.dt;\n"
    "        const bool tess = (p.flags & 2u) != 0u;\n"
    "        if (p.rk4 == 0u) {\n"
    "            const float w1 = 1.35120719195965777f;\n"
    "            const float w0 = -1.70241438391931554f;\n"
    "            const float c1dt = (0.5f * w1) * dt;\n"
    "            const float c2dt = (0.5f * (w0 + w1)) * dt;\n"
    "            const float w1dt = w1 * dt;\n"
    "            const float w0dt = w0 * dt;\n"
    "            const float tc0 = 0.5f * w1;\n"
    "            const float tc2 = 1.0f - 0.5f * w1;\n"
    "            for (uint s = 0u; s < p.n_steps; s++) {\n"
    "                const float sf = (float)s;\n"
    "                float2 cs = float2(1.0f, 0.0f);\n"
    "                cadd(rh, rl, c1dt * vh);\n"
    "                rl = fma(float3(c1dt), vl, rl);\n"
    "                if (tess) cs = body_cs(p, sf, tc0);\n"
    "                float3 a = prop_accel(p, rh, vh, cs, bc, rmin);\n"
    "                cadd(vh, vl, w1dt * a);\n"
    "                cadd(rh, rl, c2dt * vh);\n"
    "                rl = fma(float3(c2dt), vl, rl);\n"
    "                if (tess) cs = body_cs(p, sf, 0.5f);\n"
    "                a = prop_accel(p, rh, vh, cs, bc, rmin);\n"
    "                cadd(vh, vl, w0dt * a);\n"
    "                cadd(rh, rl, c2dt * vh);\n"
    "                rl = fma(float3(c2dt), vl, rl);\n"
    "                if (tess) cs = body_cs(p, sf, tc2);\n"
    "                a = prop_accel(p, rh, vh, cs, bc, rmin);\n"
    "                cadd(vh, vl, w1dt * a);\n"
    "                cadd(rh, rl, c1dt * vh);\n"
    "                rl = fma(float3(c1dt), vl, rl);\n"
    "            }\n"
    "        } else {\n"
    "            const float hdt = 0.5f * dt, sdt = dt / 6.0f;\n"
    "            for (uint s = 0u; s < p.n_steps; s++) {\n"
    "                const float sf = (float)s;\n"
    "                float2 cs0 = float2(1.0f, 0.0f), cs1 = cs0, cs2 = cs0;\n"
    "                if (tess) {\n"
    "                    cs0 = body_cs(p, sf, 0.0f);\n"
    "                    cs1 = body_cs(p, sf, 0.5f);\n"
    "                    cs2 = body_cs(p, sf, 1.0f);\n"
    "                }\n"
    "                float3 k1 = prop_accel(p, rh, vh, cs0, bc, rmin);\n"
    "                float3 v2 = vh + hdt * k1;\n"
    "                float3 k2 = prop_accel(p, rh + hdt * vh, v2, cs1, bc, rmin);\n"
    "                float3 v3 = vh + hdt * k2;\n"
    "                float3 k3 = prop_accel(p, rh + hdt * v2, v3, cs1, bc, rmin);\n"
    "                float3 v4 = vh + dt * k3;\n"
    "                float3 k4 = prop_accel(p, rh + dt * v3, v4, cs2, bc, rmin);\n"
    "                cadd(rh, rl, sdt * (vh + 2.0f * (v2 + v3) + v4));\n"
    "                rl = fma(float3(dt), vl, rl);\n"
    "                cadd(vh, vl, sdt * (k1 + 2.0f * (k2 + k3) + k4));\n"
    "            }\n"
    "        }\n"
    "        float3 ro = rh + rl, vo = vh + vl;\n"
    "        if (any(!isfinite(r0)) || any(!isfinite(v0)) ||\n"
    "            any(!isfinite(ro)) || any(!isfinite(vo)) ||\n"
    "            ((p.flags & 4u) != 0u && !isfinite(bc))) {\n"
    "            err = AS_NF;\n"
    "        } else if ((p.flags & 4u) != 0u && bc < 0.0f) {\n"
    "            err = AS_RANGE;\n"
    "        } else if (!(rmin >= p.min_r)) {\n"
    "            err = isfinite(rmin) ? AS_RANGE : AS_NF;\n"
    "        }\n"
    "        if (err != 0u) {\n"
    "            ro = float3(0.0f);\n"
    "            vo = float3(0.0f);\n"
    "        } else if (p.stats != 0u) {\n"
    "            float2 cs0 = float2(1.0f, 0.0f), cs1 = cs0;\n"
    "            if (tess) {\n"
    "                cs0 = body_cs(p, 0.0f, 0.0f);\n"
    "                cs1 = body_cs(p, (float)p.n_steps, 0.0f);\n"
    "            }\n"
    "            float e0 = prop_energy(p, r0, v0, cs0);\n"
    "            float e1 = prop_energy(p, ro, vo, cs1);\n"
    "            float3 h0 = cross(r0, v0);\n"
    "            float hz1 = ro.x * vo.y - ro.y * vo.x;\n"
    "            float hn = norm3_safe(h0);\n"
    "            de = fabs(e1 - e0) / max(fabs(e0), FLT_MIN);\n"
    "            dhz = hn > 0.0f ? fabs(hz1 - h0.z) / hn : 0.0f;\n"
    "            rmin_out = rmin;\n"
    "        }\n"
    "        xout[2u * gid] = packed_float3(ro);\n"
    "        xout[2u * gid + 1u] = packed_float3(vo);\n"
    "    }\n"
    "    st_err(st, err);\n"
    "    if (p.stats != 0u) {\n"
    "        st_max(&st->mx0, de);\n"
    "        st_max(&st->mx1, dhz);\n"
    "        st_min(&st->mn0, rmin_out);\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---------------------------------------------------------------------------\n"
    "// Izzo (2015) Lambert\n"
    "// ---------------------------------------------------------------------------\n"
    "\n"
    "struct LamG {\n"
    "    float lam, l2, l3, l5, m;\n"
    "};\n"
    "\n"
    "inline float t_minus_sin(float t)\n"
    "{\n"
    "    if (fabs(t) < 1.0f) {\n"
    "        float t2 = t * t;\n"
    "        float s = 1.66666667e-1f - t2 * (8.33333333e-3f - t2 * (1.98412698e-4f -\n"
    "                  t2 * (2.75573192e-6f - t2 * 2.50521084e-8f)));\n"
    "        return t * t2 * s;\n"
    "    }\n"
    "    return t - sin(t);\n"
    "}\n"
    "\n"
    "inline float sinh_minus_t(float t)\n"
    "{\n"
    "    if (fabs(t) < 1.0f) {\n"
    "        float t2 = t * t;\n"
    "        float s = 1.66666667e-1f + t2 * (8.33333333e-3f + t2 * (1.98412698e-4f +\n"
    "                  t2 * (2.75573192e-6f + t2 * 2.50521084e-8f)));\n"
    "        return t * t2 * s;\n"
    "    }\n"
    "    return sinh(t) - t;\n"
    "}\n"
    "\n"
    "inline float lam_tof(thread const LamG &g, float x)\n"
    "{\n"
    "    const float lam = g.lam, l2 = g.l2;\n"
    "    const float dist = fabs(x - 1.0f);\n"
    "    const float omx2 = 1.0f - x * x;\n"
    "    if (dist < 0.01f) {\n"
    "        float y = sqrt(1.0f - l2 * omx2);\n"
    "        float eta = y - lam * x;\n"
    "        float s1 = 0.5f * (1.0f - lam - x * eta);\n"
    "        float sum = 1.0f, term = 1.0f;\n"
    "        for (uint j = 0u; j < 32u; j++) {\n"
    "            term *= (3.0f + (float)j) / (2.5f + (float)j) * s1;\n"
    "            sum += term;\n"
    "            if (fabs(term) < 1e-8f * fabs(sum)) break;\n"
    "        }\n"
    "        float q = 4.0f / 3.0f * sum;\n"
    "        float t = 0.5f * (eta * eta * eta * q + 4.0f * lam * eta);\n"
    "        if (g.m > 0.0f) t += g.m * AS_PI / pow(fabs(omx2), 1.5f);\n"
    "        return t;\n"
    "    }\n"
    "    if (dist < 0.2f) {\n"
    "        if (x < 1.0f) {\n"
    "            float a = 1.0f / omx2;\n"
    "            float al = 2.0f * acos(x);\n"
    "            float be = 2.0f * asin(sqrt(l2 * omx2));\n"
    "            if (lam < 0.0f) be = -be;\n"
    "            return 0.5f * a * sqrt(a) *\n"
    "                   (t_minus_sin(al) - t_minus_sin(be) + AS_TWO_PI * g.m);\n"
    "        }\n"
    "        float ma = -1.0f / omx2;\n"
    "        float al = 2.0f * acosh(x);\n"
    "        float be = 2.0f * asinh(sqrt(-l2 * omx2));\n"
    "        if (lam < 0.0f) be = -be;\n"
    "        return 0.5f * ma * sqrt(ma) * (sinh_minus_t(al) - sinh_minus_t(be));\n"
    "    }\n"
    "    float E = x * x - 1.0f;\n"
    "    float rho = fabs(E);\n"
    "    float z = sqrt(1.0f + l2 * E);\n"
    "    float y = sqrt(rho);\n"
    "    float gg = x * z - lam * E;\n"
    "    float d;\n"
    "    if (E < 0.0f) {\n"
    "        d = g.m * AS_PI + acos(clamp(gg, -1.0f, 1.0f));\n"
    "    } else {\n"
    "        d = log(y * (z - lam * x) + gg);\n"
    "    }\n"
    "    return (x - lam * z - d / y) / E;\n"
    "}\n"
    "\n"
    "inline float3 lam_derivs(thread const LamG &g, float x, float T)\n"
    "{\n"
    "    float umx2 = 1.0f - x * x;\n"
    "    float y = sqrt(1.0f - g.l2 * umx2);\n"
    "    float y3 = y * y * y, y5 = y3 * y * y;\n"
    "    float d1 = (3.0f * T * x - 2.0f + 2.0f * g.l3 * x / y) / umx2;\n"
    "    float d2 = (3.0f * T + 5.0f * x * d1 + 2.0f * (1.0f - g.l2) * g.l3 / y3) /\n"
    "               umx2;\n"
    "    float d3 = (7.0f * x * d2 + 8.0f * d1 -\n"
    "                6.0f * (1.0f - g.l2) * g.l5 * x / y5) / umx2;\n"
    "    return float3(d1, d2, d3);\n"
    "}\n"
    "\n"
    "inline uint lam_householder(thread const LamG &g, float T, thread float &x,\n"
    "                            thread uint &iters)\n"
    "{\n"
    "    float xc = x;\n"
    "    for (uint it = 0u; it < 15u; it++) {\n"
    "        if (fabs(1.0f - xc * xc) < 1e-6f) xc = xc > 0.0f ? xc - 1e-3f : xc + 1e-3f;\n"
    "        float t = lam_tof(g, xc);\n"
    "        float3 d = lam_derivs(g, xc, t);\n"
    "        float dl = t - T;\n"
    "        float d12 = d.x * d.x;\n"
    "        float den = d.x * (d12 - dl * d.y) + d.z * dl * dl / 6.0f;\n"
    "        if (!isfinite(den) || den == 0.0f) return AS_RANGE;\n"
    "        float xn = xc - dl * (d12 - dl * d.y * 0.5f) / den;\n"
    "        if (!isfinite(xn)) return AS_RANGE;\n"
    "        if (xn <= -1.0f) xn = 0.5f * (xc - 1.0f);\n"
    "        float dx = fabs(xn - xc);\n"
    "        xc = xn;\n"
    "        if (dx <= 1e-5f * (1.0f + fabs(xc))) {\n"
    "            x = xc;\n"
    "            iters = it + 1u;\n"
    "            return 0u;\n"
    "        }\n"
    "    }\n"
    "    float t = lam_tof(g, xc);\n"
    "    x = xc;\n"
    "    iters = 15u;\n"
    "    return fabs(t - T) <= 1e-4f * T ? 0u : AS_RANGE;\n"
    "}\n"
    "\n"
    "// a * b - c * d to within 1.5 ulp of the result (Kahan, with one FMA each).\n"
    "inline float diff_prod(float a, float b, float c, float d)\n"
    "{\n"
    "    float w = c * d;\n"
    "    float e = fma(-c, d, w);\n"
    "    float f = fma(a, b, -w);\n"
    "    return f + e;\n"
    "}\n"
    "\n"
    "inline uint lambert_item(float3 r1, float3 r2, float tof, float mu, uint revs,\n"
    "                         uint flags, thread float3 &v1, thread float3 &v2,\n"
    "                         thread uint &iters)\n"
    "{\n"
    "    iters = 0u;\n"
    "    if (!(tof > 0.0f)) return AS_RANGE;\n"
    "    float3 cv = r2 - r1;\n"
    "    float c = sqrt(dot(cv, cv));\n"
    "    float r1n = sqrt(dot(r1, r1));\n"
    "    float r2n = sqrt(dot(r2, r2));\n"
    "    if (!(r1n > 0.0f) || !(r2n > 0.0f) || !(c > 0.0f)) return AS_RANGE;\n"
    "    float s = 0.5f * (r1n + r2n + c);\n"
    "    float3 i1 = r1 / r1n, i2 = r2 / r2n;\n"
    "    // The plane from the exact cross product of the inputs, and lambda from\n"
    "    // s (s - c) = r1 r2 cos^2(theta / 2), stay accurate next to 180 degrees\n"
    "    // where 1 - c / s and cross(i1, i2) cancel.\n"
    "    float3 h = float3(diff_prod(r1.y, r2.z, r1.z, r2.y),\n"
    "                      diff_prod(r1.z, r2.x, r1.x, r2.z),\n"
    "                      diff_prod(r1.x, r2.y, r1.y, r2.x));\n"
    "    float hn = sqrt(dot(h, h));\n"
    "    if (!(hn > 1e-6f * r1n * r2n)) return AS_RANGE;\n"
    "    h /= hn;\n"
    "    float3 ib = i1 + i2;\n"
    "    float lam = min(sqrt(r1n * r2n) * 0.5f * sqrt(dot(ib, ib)) / s, 1.0f);\n"
    "    float3 t1, t2;\n"
    "    if (h.z < 0.0f) {\n"
    "        lam = -lam;\n"
    "        t1 = cross(i1, h);\n"
    "        t2 = cross(i2, h);\n"
    "    } else {\n"
    "        t1 = cross(h, i1);\n"
    "        t2 = cross(h, i2);\n"
    "    }\n"
    "    if ((flags & 1u) != 0u) {\n"
    "        lam = -lam;\n"
    "        t1 = -t1;\n"
    "        t2 = -t2;\n"
    "    }\n"
    "    LamG g;\n"
    "    g.lam = lam;\n"
    "    g.l2 = lam * lam;\n"
    "    g.l3 = g.l2 * lam;\n"
    "    g.l5 = g.l3 * g.l2;\n"
    "    g.m = (float)revs;\n"
    "    const float T = sqrt(2.0f * mu / (s * s * s)) * tof;\n"
    "    float x;\n"
    "    if (revs == 0u) {\n"
    "        float t00 = acos(lam) + lam * sqrt(1.0f - g.l2);\n"
    "        float t1v = 2.0f / 3.0f * (1.0f - g.l3);\n"
    "        if (T >= t00) {\n"
    "            x = pow(t00 / T, 2.0f / 3.0f) - 1.0f;\n"
    "        } else if (T <= t1v) {\n"
    "            x = 2.5f * t1v * (t1v - T) / (T * (1.0f - g.l5)) + 1.0f;\n"
    "        } else {\n"
    "            x = exp(0.69314718f * log(T / t00) / log(t1v / t00)) - 1.0f;\n"
    "        }\n"
    "    } else {\n"
    "        float xm = 0.0f;\n"
    "        for (uint it = 0u; it < 30u; it++) {\n"
    "            float tm = lam_tof(g, xm);\n"
    "            float3 d = lam_derivs(g, xm, tm);\n"
    "            float den = 2.0f * d.y * d.y - d.x * d.z;\n"
    "            if (!isfinite(den) || den == 0.0f) break;\n"
    "            float xn = xm - 2.0f * d.x * d.y / den;\n"
    "            if (!isfinite(xn) || xn <= -1.0f || xn >= 1.0f) break;\n"
    "            float dx = fabs(xn - xm);\n"
    "            xm = xn;\n"
    "            if (dx < 1e-7f) break;\n"
    "        }\n"
    "        float tmin = lam_tof(g, xm);\n"
    "        if (!(T >= tmin)) return AS_RANGE;\n"
    "        float mp = (float)revs * AS_PI;\n"
    "        if ((flags & 2u) != 0u) {\n"
    "            float t = pow(8.0f * T / mp, 2.0f / 3.0f);\n"
    "            x = (t - 1.0f) / (t + 1.0f);\n"
    "        } else {\n"
    "            float t = pow((mp + AS_PI) / (8.0f * T), 2.0f / 3.0f);\n"
    "            x = (t - 1.0f) / (t + 1.0f);\n"
    "        }\n"
    "    }\n"
    "    uint e = lam_householder(g, T, x, iters);\n"
    "    if (e != 0u) return e;\n"
    "    if (revs > 0u && !(x > -1.0f && x < 1.0f)) return AS_RANGE;\n"
    "    float gam = sqrt(mu * s / 2.0f);\n"
    "    float rho = (r1n - r2n) / c;\n"
    "    float sig = sqrt(max(0.0f, 1.0f - rho * rho));\n"
    "    float y = sqrt(1.0f - g.l2 + g.l2 * x * x);\n"
    "    float vr1 = gam * ((lam * y - x) - rho * (lam * y + x)) / r1n;\n"
    "    float vr2 = -gam * ((lam * y - x) + rho * (lam * y + x)) / r2n;\n"
    "    float vt = gam * sig * (y + lam * x);\n"
    "    v1 = vr1 * i1 + (vt / r1n) * t1;\n"
    "    v2 = vr2 * i2 + (vt / r2n) * t2;\n"
    "    return 0u;\n"
    "}\n"
    "\n"
    "kernel void astro_lambert(device const packed_float3 *r1b [[buffer(0)]],\n"
    "                          device const packed_float3 *r2b [[buffer(1)]],\n"
    "                          device const float *tofb [[buffer(2)]],\n"
    "                          device packed_float3 *v1b [[buffer(3)]],\n"
    "                          device packed_float3 *v2b [[buffer(4)]],\n"
    "                          device AstroState *st [[buffer(5)]],\n"
    "                          constant PLam &p [[buffer(6)]],\n"
    "                          uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint err = 0u, failed = 0u;\n"
    "    float itf = 0.0f, m1 = 0.0f, m2 = 0.0f;\n"
    "    if (gid < p.n) {\n"
    "        float3 r1 = float3(r1b[gid]), r2 = float3(r2b[gid]);\n"
    "        float tof = tofb[gid];\n"
    "        float3 v1 = float3(0.0f), v2 = float3(0.0f);\n"
    "        uint it = 0u;\n"
    "        if (!isfinite(tof) || any(!isfinite(r1)) || any(!isfinite(r2))) {\n"
    "            err = AS_NF;\n"
    "        } else {\n"
    "            err = lambert_item(r1, r2, tof, p.mu, p.revs, p.flags, v1, v2, it);\n"
    "            if (err == 0u && (any(!isfinite(v1)) || any(!isfinite(v2)))) {\n"
    "                err = AS_NF;\n"
    "            }\n"
    "        }\n"
    "        if (err != 0u) {\n"
    "            failed = 1u;\n"
    "            v1 = float3(0.0f);\n"
    "            v2 = float3(0.0f);\n"
    "        } else if (p.stats != 0u) {\n"
    "            itf = (float)it;\n"
    "            m1 = norm3_safe(v1);\n"
    "            m2 = norm3_safe(v2);\n"
    "        }\n"
    "        v1b[gid] = packed_float3(v1);\n"
    "        v2b[gid] = packed_float3(v2);\n"
    "    }\n"
    "    st_err(st, err);\n"
    "    st_count(st, failed);\n"
    "    if (p.stats != 0u) {\n"
    "        st_max(&st->mx0, itf);\n"
    "        st_max(&st->mx1, m1);\n"
    "        st_max(&st->mx2, m2);\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---------------------------------------------------------------------------\n"
    "// Conjunction screening\n"
    "// ---------------------------------------------------------------------------\n"
    "\n"
    "inline float i0e(float x)\n"
    "{\n"
    "    if (x < 15.0f) {\n"
    "        float q = 0.25f * x * x, t = 1.0f, s = 1.0f;\n"
    "        for (uint k = 1u; k < 64u; k++) {\n"
    "            float fk = (float)k;\n"
    "            t *= q / (fk * fk);\n"
    "            s += t;\n"
    "            if (t < 1e-8f * s) break;\n"
    "        }\n"
    "        return s * exp(-x);\n"
    "    }\n"
    "    float ix = 1.0f / x, t = 1.0f, s = 1.0f;\n"
    "    for (uint k = 1u; k <= 10u; k++) {\n"
    "        float a = 2.0f * (float)k - 1.0f;\n"
    "        t *= a * a / (8.0f * (float)k) * ix;\n"
    "        s += t;\n"
    "    }\n"
    "    return s * rsqrt(AS_TWO_PI * x);\n"
    "}\n"
    "\n"
    "// Foster: the isotropic 2D Gaussian (sigma, centred at miss distance d) over\n"
    "// the hard-body disk, reduced to a radial integral of the scaled Bessel I0\n"
    "// and taken by 64-point Gauss-Legendre where the exponent is within 50 of its\n"
    "// smallest value on the disk (at c = min(d, rad)).\n"
    "inline float pc_foster(float d, float rad, float sg, constant float2 *gl)\n"
    "{\n"
    "    if (!(rad > 0.0f)) return 0.0f;\n"
    "    float c = min(d, rad);\n"
    "    float reach = sqrt((d - c) * (d - c) + 100.0f * sg * sg);\n"
    "    float lo = max(0.0f, d - reach), hi = min(rad, d + 10.0f * sg);\n"
    "    if (!(hi > lo)) return 0.0f;\n"
    "    float half_w = 0.5f * (hi - lo), mid = 0.5f * (hi + lo);\n"
    "    float is2 = 1.0f / (sg * sg);\n"
    "    float acc = 0.0f;\n"
    "    for (uint i = 0u; i < 64u; i++) {\n"
    "        float rho = fma(half_w, gl[i].x, mid);\n"
    "        float e2 = (rho - c) * (rho + c - 2.0f * d);\n"
    "        acc += gl[i].y * rho * exp(-0.5f * e2 * is2) * i0e(rho * d * is2);\n"
    "    }\n"
    "    float base = exp(-0.5f * (d - c) * (d - c) * is2);\n"
    "    return min(1.0f, base * acc * half_w * is2);\n"
    "}\n"
    "\n"
    "kernel void astro_conj_ephem(device const packed_float3 *prim [[buffer(0)]],\n"
    "                             device const packed_float3 *cat [[buffer(1)]],\n"
    "                             device const float *psig [[buffer(2)]],\n"
    "                             device const float *csig [[buffer(3)]],\n"
    "                             device float *eph [[buffer(4)]],\n"
    "                             device float2 *aps [[buffer(5)]],\n"
    "                             device AstroState *st [[buffer(6)]],\n"
    "                             constant PConj &p [[buffer(7)]],\n"
    "                             uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    const uint total = p.n_obj * (p.k + 1u);\n"
    "    uint err = 0u;\n"
    "    if (gid < total) {\n"
    "        const uint k = gid / p.n_obj;\n"
    "        const uint o = gid - k * p.n_obj;\n"
    "        const bool is_p = o < p.np;\n"
    "        device const packed_float3 *src = is_p ? prim + 2u * o\n"
    "                                               : cat + 2u * (o - p.np);\n"
    "        float3 r = float3(src[0]), v = float3(src[1]);\n"
    "        float3 ro = float3(NAN), vo = float3(NAN);\n"
    "        const bool nf = any(!isfinite(r)) || any(!isfinite(v));\n"
    "        if (nf) {\n"
    "            err = AS_NF;\n"
    "        } else {\n"
    "            KepSol ks;\n"
    "            uint e = kep_solve(r, v, p.dtk * (float)k, p.mu, p.sqmu, ks);\n"
    "            if (e != 0u) {\n"
    "                err = e;\n"
    "            } else {\n"
    "                KepFG c = kep_coeffs(ks);\n"
    "                ro = c.f * r + c.g * v;\n"
    "                vo = c.fd * r + c.gd * v;\n"
    "            }\n"
    "        }\n"
    "        device float *dst = eph + (size_t)gid * 6u;\n"
    "        dst[0] = ro.x;\n"
    "        dst[1] = ro.y;\n"
    "        dst[2] = ro.z;\n"
    "        dst[3] = vo.x;\n"
    "        dst[4] = vo.y;\n"
    "        dst[5] = vo.z;\n"
    "        if (k == 0u) {\n"
    "            float sgm = is_p ? (p.has_psig != 0u ? psig[o] : p.sigma)\n"
    "                             : (p.has_csig != 0u ? csig[o - p.np] : p.sigma);\n"
    "            if (!isfinite(sgm)) err |= AS_NF;\n"
    "            else if (!(sgm > 0.0f)) err |= AS_RANGE;\n"
    "            float2 a = float2(INFINITY, -INFINITY);\n"
    "            if (!nf) {\n"
    "                float rn = sqrt(dot(r, r));\n"
    "                if (rn > 0.0f && isfinite(rn)) {\n"
    "                    float al = 2.0f / rn - dot(v, v) / p.mu;\n"
    "                    float3 h = cross(r, v);\n"
    "                    float pp = dot(h, h) / p.mu;\n"
    "                    // The eccentricity vector keeps e to about 1e-7 for\n"
    "                    // near-circular orbits, where 1 - p * alpha cancels.\n"
    "                    float3 ev = (dot(v, v) / p.mu - 1.0f / rn) * r -\n"
    "                                (dot(r, v) / p.mu) * v;\n"
    "                    float ec = sqrt(dot(ev, ev));\n"
    "                    a.x = pp / (1.0f + ec);\n"
    "                    a.y = (al > 0.0f && ec < 1.0f) ? pp / (1.0f - ec) : INFINITY;\n"
    "                } else {\n"
    "                    err |= AS_RANGE;\n"
    "                }\n"
    "            }\n"
    "            aps[o] = a;\n"
    "        }\n"
    "    }\n"
    "    st_err(st, err);\n"
    "}\n"
    "\n"
    "kernel void astro_conj_spheres(device const float *eph [[buffer(0)]],\n"
    "                               device float4 *sph [[buffer(1)]],\n"
    "                               constant PConj &p [[buffer(2)]],\n"
    "                               uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid >= p.n_obj * p.k) return;\n"
    "    device const float *e0 = eph + (size_t)gid * 6u;\n"
    "    device const float *e1 = e0 + (size_t)p.n_obj * 6u;\n"
    "    float3 p0 = float3(e0[0], e0[1], e0[2]), v0 = float3(e0[3], e0[4], e0[5]);\n"
    "    float3 p1 = float3(e1[0], e1[1], e1[2]), v1 = float3(e1[3], e1[4], e1[5]);\n"
    "    float h3 = p.dtk / 3.0f;\n"
    "    float3 b1 = p0 + h3 * v0, b2 = p1 - h3 * v1;\n"
    "    float3 cen = 0.25f * (p0 + b1 + b2 + p1);\n"
    "    float rad = max(max(length(p0 - cen), length(b1 - cen)),\n"
    "                    max(length(b2 - cen), length(p1 - cen)));\n"
    "    rad += 2e-5f * length(cen);\n"
    "    sph[gid] = float4(cen, rad);\n"
    "}\n"
    "\n"
    "inline float hermite_min(float3 p0, float3 v0, float3 p1, float3 v1, float dtk,\n"
    "                         thread float &s_out, thread float &spd)\n"
    "{\n"
    "    float3 A = p0, B = dtk * v0;\n"
    "    float3 C = 3.0f * (p1 - p0) - dtk * (2.0f * v0 + v1);\n"
    "    float3 D = 2.0f * (p0 - p1) + dtk * (v0 + v1);\n"
    "    float bs = 0.0f, bf = INFINITY;\n"
    "    for (uint i = 0u; i <= 4u; i++) {\n"
    "        float s = 0.25f * (float)i;\n"
    "        float3 P = A + s * (B + s * (C + s * D));\n"
    "        float f = dot(P, P);\n"
    "        if (f < bf) {\n"
    "            bf = f;\n"
    "            bs = s;\n"
    "        }\n"
    "    }\n"
    "    float s = bs;\n"
    "    for (uint it = 0u; it < 8u; it++) {\n"
    "        float3 P = A + s * (B + s * (C + s * D));\n"
    "        float3 dP = B + s * (2.0f * C + 3.0f * s * D);\n"
    "        float3 ddP = 2.0f * C + 6.0f * s * D;\n"
    "        float g = dot(P, dP), gp = dot(dP, dP) + dot(P, ddP);\n"
    "        if (!(gp > 0.0f)) break;\n"
    "        float sn = clamp(s - g / gp, 0.0f, 1.0f);\n"
    "        float ds = fabs(sn - s);\n"
    "        s = sn;\n"
    "        if (ds < 1e-7f) break;\n"
    "    }\n"
    "    float3 P = A + s * (B + s * (C + s * D));\n"
    "    float f = dot(P, P);\n"
    "    if (!(f <= bf)) {\n"
    "        s = bs;\n"
    "        f = bf;\n"
    "    }\n"
    "    float3 dP = B + s * (2.0f * C + 3.0f * s * D);\n"
    "    s_out = s;\n"
    "    spd = sqrt(dot(dP, dP)) / dtk;\n"
    "    return sqrt(f);\n"
    "}\n"
    "\n"
    "kernel void astro_conj_screen(device const float4 *sph [[buffer(0)]],\n"
    "                              device const float2 *aps [[buffer(1)]],\n"
    "                              device const float *eph [[buffer(2)]],\n"
    "                              device const float *psig [[buffer(3)]],\n"
    "                              device const float *csig [[buffer(4)]],\n"
    "                              device atomic_uint *count [[buffer(5)]],\n"
    "                              device uint *idx_out [[buffer(6)]],\n"
    "                              device float *data [[buffer(7)]],\n"
    "                              device AstroState *st [[buffer(8)]],\n"
    "                              constant PConj &p [[buffer(9)]],\n"
    "                              constant float2 *gl [[buffer(10)]],\n"
    "                              uint2 tgp [[threadgroup_position_in_grid]],\n"
    "                              uint lid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    threadgroup float4 tsph[CONJ_KC * CONJ_PT];\n"
    "    threadgroup float2 taps[CONJ_PT];\n"
    "    const uint c = tgp.y * CONJ_TG + lid;\n"
    "    const uint p0 = tgp.x * CONJ_PT;\n"
    "    if (lid < CONJ_PT) {\n"
    "        uint pp = p0 + lid;\n"
    "        taps[lid] = pp < p.np ? aps[pp] : float2(INFINITY, -INFINITY);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const bool cv = c < p.nc;\n"
    "    const uint co = p.np + c;\n"
    "    const float2 ca = cv ? aps[co] : float2(INFINITY, -INFINITY);\n"
    "    const float thr = p.thr;\n"
    "    uint mask = 0u;\n"
    "    for (uint q = 0u; q < CONJ_PT; q++) {\n"
    "        float2 pa = taps[q];\n"
    "        float rp = max(pa.x, ca.x);\n"
    "        float gap = rp - min(pa.y, ca.y);\n"
    "        if (isfinite(rp) && gap <= thr + 2e-5f * rp) mask |= 1u << q;\n"
    "    }\n"
    "    float bd[CONJ_PT], bt[CONJ_PT], bv[CONJ_PT];\n"
    "    for (uint q = 0u; q < CONJ_PT; q++) {\n"
    "        bd[q] = INFINITY;\n"
    "        bt[q] = 0.0f;\n"
    "        bv[q] = 0.0f;\n"
    "    }\n"
    "    const uint no6 = p.n_obj * 6u;\n"
    "    for (uint kc = 0u; kc < p.k; kc += CONJ_KC) {\n"
    "        const uint kn = min(CONJ_KC, p.k - kc);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint i = lid; i < kn * CONJ_PT; i += CONJ_TG) {\n"
    "            uint kk = i / CONJ_PT, q = i - kk * CONJ_PT;\n"
    "            uint pp = p0 + q;\n"
    "            tsph[i] = pp < p.np ? sph[(kc + kk) * p.n_obj + pp] : float4(NAN);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (mask == 0u) continue;\n"
    "        for (uint kk = 0u; kk < kn; kk++) {\n"
    "            const uint k = kc + kk;\n"
    "            const float4 cs = sph[k * p.n_obj + co];\n"
    "            uint cand = 0u;\n"
    "            for (uint q = 0u; q < CONJ_PT; q++) {\n"
    "                float4 ps = tsph[kk * CONJ_PT + q];\n"
    "                float3 d = ps.xyz - cs.xyz;\n"
    "                float lim = ps.w + cs.w + thr;\n"
    "                if (((mask >> q) & 1u) != 0u && dot(d, d) <= lim * lim) {\n"
    "                    cand |= 1u << q;\n"
    "                }\n"
    "            }\n"
    "            while (cand != 0u) {\n"
    "                const uint q = ctz(cand);\n"
    "                cand &= cand - 1u;\n"
    "                device const float *a0 = eph + k * no6 + (p0 + q) * 6u;\n"
    "                device const float *a1 = a0 + no6;\n"
    "                device const float *b0 = eph + k * no6 + co * 6u;\n"
    "                device const float *b1 = b0 + no6;\n"
    "                float3 rp0 = float3(a0[0] - b0[0], a0[1] - b0[1], a0[2] - b0[2]);\n"
    "                float3 rv0 = float3(a0[3] - b0[3], a0[4] - b0[4], a0[5] - b0[5]);\n"
    "                float3 rp1 = float3(a1[0] - b1[0], a1[1] - b1[1], a1[2] - b1[2]);\n"
    "                float3 rv1 = float3(a1[3] - b1[3], a1[4] - b1[4], a1[5] - b1[5]);\n"
    "                float s, spd;\n"
    "                float dm = hermite_min(rp0, rv0, rp1, rv1, p.dtk, s, spd);\n"
    "                for (uint w = 0u; w < CONJ_PT; w++) {\n"
    "                    bool upd = (w == q) && dm < bd[w];\n"
    "                    bd[w] = upd ? dm : bd[w];\n"
    "                    bt[w] = upd ? ((float)k + s) * p.dtk : bt[w];\n"
    "                    bv[w] = upd ? spd : bv[w];\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    uint evm = 0u;\n"
    "    for (uint q = 0u; q < CONJ_PT; q++) {\n"
    "        if (bd[q] < thr) evm |= 1u << q;\n"
    "    }\n"
    "    uint err = 0u, nev = 0u;\n"
    "    float mmin = INFINITY, mpc = 0.0f;\n"
    "    while (evm != 0u) {\n"
    "        const uint q = ctz(evm);\n"
    "        evm &= evm - 1u;\n"
    "        float dmin = 0.0f, tca = 0.0f, spd = 0.0f;\n"
    "        for (uint w = 0u; w < CONJ_PT; w++) {\n"
    "            if (w == q) {\n"
    "                dmin = bd[w];\n"
    "                tca = bt[w];\n"
    "                spd = bv[w];\n"
    "            }\n"
    "        }\n"
    "        const uint pp = p0 + q;\n"
    "        float sp = p.has_psig != 0u ? psig[pp] : p.sigma;\n"
    "        float sc = p.has_csig != 0u ? csig[c] : p.sigma;\n"
    "        if (!(isfinite(sp) && sp > 0.0f && isfinite(sc) && sc > 0.0f)) {\n"
    "            err |= (isfinite(sp) && isfinite(sc)) ? AS_RANGE : AS_NF;\n"
    "            continue;\n"
    "        }\n"
    "        float pc = pc_foster(dmin, p.hbr, sqrt(sp * sp + sc * sc), gl);\n"
    "        uint slot = atomic_fetch_add_explicit(&count[pp], 1u,\n"
    "                                              memory_order_relaxed);\n"
    "        if (slot < p.cap) {\n"
    "            uint sl = pp * p.cap + slot;\n"
    "            idx_out[sl] = c;\n"
    "            data[4u * sl + 0u] = tca;\n"
    "            data[4u * sl + 1u] = dmin;\n"
    "            data[4u * sl + 2u] = pc;\n"
    "            data[4u * sl + 3u] = spd;\n"
    "        }\n"
    "        nev++;\n"
    "        mmin = min(mmin, dmin);\n"
    "        mpc = max(mpc, pc);\n"
    "    }\n"
    "    st_err(st, err);\n"
    "    st_count(st, nev);\n"
    "    if (p.stats != 0u) {\n"
    "        st_min(&st->mn0, mmin);\n"
    "        st_max(&st->mx0, mpc);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void astro_conj_finalize(device const uint *count [[buffer(0)]],\n"
    "                                device uint *idx_out [[buffer(1)]],\n"
    "                                device float *data [[buffer(2)]],\n"
    "                                device AstroState *st [[buffer(3)]],\n"
    "                                constant PConj &p [[buffer(4)]],\n"
    "                                uint tg [[threadgroup_position_in_grid]],\n"
    "                                uint lid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    threadgroup uint key[CONJ_SORT];\n"
    "    threadgroup ushort pos[CONJ_SORT];\n"
    "    threadgroup float4 dat[CONJ_SORT];\n"
    "    const uint cnt = count[tg];\n"
    "    const uint cap = p.cap;\n"
    "    const uint ns = min(cnt, cap);\n"
    "    const uint base = tg * cap;\n"
    "    if (lid == 0u && cnt > cap) {\n"
    "        atomic_fetch_add_explicit(&st->cnt2, 1u, memory_order_relaxed);\n"
    "        atomic_fetch_or_explicit(&st->err, AS_RANGE, memory_order_relaxed);\n"
    "    }\n"
    "    if (ns > 1u) {\n"
    "        uint n2 = 1u;\n"
    "        while (n2 < ns) n2 <<= 1u;\n"
    "        for (uint i = lid; i < n2; i += CONJ_TG) {\n"
    "            pos[i] = (ushort)i;\n"
    "            if (i < ns) {\n"
    "                uint sl = base + i;\n"
    "                key[i] = idx_out[sl];\n"
    "                dat[i] = float4(data[4u * sl], data[4u * sl + 1u],\n"
    "                                data[4u * sl + 2u], data[4u * sl + 3u]);\n"
    "            } else {\n"
    "                key[i] = 0xFFFFFFFFu;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint kb = 2u; kb <= n2; kb <<= 1u) {\n"
    "            for (uint j = kb >> 1u; j > 0u; j >>= 1u) {\n"
    "                for (uint i = lid; i < n2; i += CONJ_TG) {\n"
    "                    uint ixj = i ^ j;\n"
    "                    if (ixj > i) {\n"
    "                        bool up = (i & kb) == 0u;\n"
    "                        uint ki = key[i], kj = key[ixj];\n"
    "                        if ((ki > kj) == up) {\n"
    "                            key[i] = kj;\n"
    "                            key[ixj] = ki;\n"
    "                            ushort t = pos[i];\n"
    "                            pos[i] = pos[ixj];\n"
    "                            pos[ixj] = t;\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "        for (uint i = lid; i < ns; i += CONJ_TG) {\n"
    "            uint sl = base + i;\n"
    "            float4 d = dat[pos[i]];\n"
    "            idx_out[sl] = key[i];\n"
    "            data[4u * sl] = d.x;\n"
    "            data[4u * sl + 1u] = d.y;\n"
    "            data[4u * sl + 2u] = d.z;\n"
    "            data[4u * sl + 3u] = d.w;\n"
    "        }\n"
    "    }\n"
    "    for (uint i = ns + lid; i < cap; i += CONJ_TG) {\n"
    "        uint sl = base + i;\n"
    "        idx_out[sl] = 0xFFFFFFFFu;\n"
    "        data[4u * sl] = 0.0f;\n"
    "        data[4u * sl + 1u] = 0.0f;\n"
    "        data[4u * sl + 2u] = 0.0f;\n"
    "        data[4u * sl + 3u] = 0.0f;\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---------------------------------------------------------------------------\n"
    "// Batch orbit determination: one simdgroup per satellite\n"
    "// ---------------------------------------------------------------------------\n"
    "\n"
    "struct OdScale {\n"
    "    float du, tu, vu, om, th0;\n"
    "    float sg0, sg1, sg2;\n"
    "    uint types, n_st;\n"
    "};\n"
    "\n"
    "struct OdAcc {\n"
    "    float n[21];\n"
    "    float b[6];\n"
    "    float c;\n"
    "};\n"
    "\n"
    "inline uint od_eval(thread const OdScale &S, thread const float *x,\n"
    "                    device const float *obs, uint n_obs,\n"
    "                    device const float *stations, uint sid,\n"
    "                    thread OdAcc &A)\n"
    "{\n"
    "    for (uint i = 0u; i < 21u; i++) A.n[i] = 0.0f;\n"
    "    for (uint i = 0u; i < 6u; i++) A.b[i] = 0.0f;\n"
    "    A.c = 0.0f;\n"
    "    uint err = 0u;\n"
    "    const float3 r = float3(x[0], x[1], x[2]);\n"
    "    const float3 v = float3(x[3], x[4], x[5]);\n"
    "    for (uint k = sid; k < n_obs; k += 32u) {\n"
    "        device const float *ob = obs + (size_t)k * 6u;\n"
    "        float t = ob[0] / S.tu;\n"
    "        float sf = ob[1];\n"
    "        if (!(sf >= 0.0f && sf < (float)S.n_st) || floor(sf) != sf) {\n"
    "            err |= AS_RANGE;\n"
    "            continue;\n"
    "        }\n"
    "        uint si = (uint)sf;\n"
    "        device const float *se = stations + (size_t)si * 3u;\n"
    "        if (!isfinite(se[0]) || !isfinite(se[1]) || !isfinite(se[2])) {\n"
    "            err |= AS_NF;\n"
    "            continue;\n"
    "        }\n"
    "        KepSol ks;\n"
    "        uint e = kep_solve(r, v, t, 1.0f, 1.0f, ks);\n"
    "        if (e != 0u) {\n"
    "            err |= e;\n"
    "            continue;\n"
    "        }\n"
    "        KepFG c = kep_coeffs(ks);\n"
    "        KepGrad gr;\n"
    "        kep_grad(r, v, 1.0f, ks, c.fd, gr);\n"
    "        float3 r1 = c.f * r + c.g * v;\n"
    "        float3 v1 = c.fd * r + c.gd * v;\n"
    "        float th = S.th0 + S.om * t;\n"
    "        float ct = cos(th), stt = sin(th);\n"
    "        float ex = se[0] / S.du, ey = se[1] / S.du, ez = se[2] / S.du;\n"
    "        float3 rs = float3(ct * ex - stt * ey, stt * ex + ct * ey, ez);\n"
    "        float3 vs = float3(-S.om * rs.y, S.om * rs.x, 0.0f);\n"
    "        float rsn = sqrt(dot(rs, rs));\n"
    "        if (!isfinite(rsn)) {\n"
    "            err |= AS_NF;\n"
    "            continue;\n"
    "        }\n"
    "        if (!(rsn > 0.0f)) {\n"
    "            err |= AS_RANGE;\n"
    "            continue;\n"
    "        }\n"
    "        float3 up = rs / rsn;\n"
    "        float hxy = sqrt(up.x * up.x + up.y * up.y);\n"
    "        if (!(hxy > 0.0f)) {\n"
    "            err |= AS_RANGE;\n"
    "            continue;\n"
    "        }\n"
    "        float3 ea = float3(-up.y / hxy, up.x / hxy, 0.0f);\n"
    "        float3 no = cross(up, ea);\n"
    "        float3 rho = r1 - rs, w = v1 - vs;\n"
    "        float rn = sqrt(dot(rho, rho));\n"
    "        if (!isfinite(rn)) {\n"
    "            err |= AS_NF;\n"
    "            continue;\n"
    "        }\n"
    "        if (!(rn > 0.0f)) {\n"
    "            err |= AS_RANGE;\n"
    "            continue;\n"
    "        }\n"
    "        float3 u = rho / rn;\n"
    "        float rr = dot(rho, w) / rn;\n"
    "        float pe = dot(rho, ea), pn = dot(rho, no), pu = dot(rho, up);\n"
    "        float hz2 = pe * pe + pn * pn;\n"
    "        float hz = sqrt(hz2);\n"
    "        if ((S.types & 4u) != 0u && !(hz > 0.0f)) {\n"
    "            err |= AS_RANGE;\n"
    "            continue;\n"
    "        }\n"
    "        float pred[4] = {rn, rr, atan2(pe, pn), atan2(pu, hz)};\n"
    "        float meas[4] = {ob[2] / S.du, ob[3] / S.vu, ob[4], ob[5]};\n"
    "        float3 hr[4] = {u, (w - rr * u) / rn,\n"
    "                        hz2 > 0.0f ? (pn * ea - pe * no) / hz2 : float3(0.0f),\n"
    "                        hz > 0.0f ? (up - (pu / rn) * u) / hz : float3(0.0f)};\n"
    "        float3 hv[4] = {float3(0.0f), u, float3(0.0f), float3(0.0f)};\n"
    "        float sgm[4] = {S.sg0, S.sg1, S.sg2, S.sg2};\n"
    "        uint bits[4] = {1u, 2u, 4u, 4u};\n"
    "        for (uint m = 0u; m < 4u; m++) {\n"
    "            if ((S.types & bits[m]) == 0u) continue;\n"
    "            float res = meas[m] - pred[m];\n"
    "            if (m == 2u) res -= AS_TWO_PI * rint(res / AS_TWO_PI);\n"
    "            float ws = 1.0f / sgm[m];\n"
    "            res *= ws;\n"
    "            float a1 = dot(hr[m], r), a2 = dot(hr[m], v);\n"
    "            float a3 = dot(hv[m], r), a4 = dot(hv[m], v);\n"
    "            float J[6];\n"
    "            J[0] = c.f * hr[m].x + c.fd * hv[m].x;\n"
    "            J[1] = c.f * hr[m].y + c.fd * hv[m].y;\n"
    "            J[2] = c.f * hr[m].z + c.fd * hv[m].z;\n"
    "            J[3] = c.g * hr[m].x + c.gd * hv[m].x;\n"
    "            J[4] = c.g * hr[m].y + c.gd * hv[m].y;\n"
    "            J[5] = c.g * hr[m].z + c.gd * hv[m].z;\n"
    "            for (uint q = 0u; q < 6u; q++) {\n"
    "                J[q] = ws * (J[q] + a1 * gr.f[q] + a2 * gr.g[q] +\n"
    "                             a3 * gr.fd[q] + a4 * gr.gd[q]);\n"
    "            }\n"
    "            uint idx = 0u;\n"
    "            for (uint pq = 0u; pq < 6u; pq++) {\n"
    "                A.b[pq] += J[pq] * res;\n"
    "                for (uint q = 0u; q <= pq; q++) {\n"
    "                    A.n[idx] += J[pq] * J[q];\n"
    "                    idx++;\n"
    "                }\n"
    "            }\n"
    "            A.c += res * res;\n"
    "        }\n"
    "    }\n"
    "    for (uint i = 0u; i < 21u; i++) A.n[i] = simd_sum(A.n[i]);\n"
    "    for (uint i = 0u; i < 6u; i++) A.b[i] = simd_sum(A.b[i]);\n"
    "    A.c = simd_sum(A.c);\n"
    "    err = simd_or(err);\n"
    "    if (err == 0u && !isfinite(A.c)) err = AS_NF;\n"
    "    return err;\n"
    "}\n"
    "\n"
    "inline bool chol6(thread const float *A, thread float *L)\n"
    "{\n"
    "    for (uint i = 0u; i < 6u; i++) {\n"
    "        for (uint j = 0u; j <= i; j++) {\n"
    "            float s = A[i * (i + 1u) / 2u + j];\n"
    "            for (uint k = 0u; k < j; k++) {\n"
    "                s -= L[i * (i + 1u) / 2u + k] * L[j * (j + 1u) / 2u + k];\n"
    "            }\n"
    "            if (i == j) {\n"
    "                if (!(s > 0.0f)) return false;\n"
    "                L[i * (i + 1u) / 2u + i] = sqrt(s);\n"
    "            } else {\n"
    "                L[i * (i + 1u) / 2u + j] = s / L[j * (j + 1u) / 2u + j];\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    return true;\n"
    "}\n"
    "\n"
    "inline void chol6_solve(thread const float *L, thread const float *b,\n"
    "                        thread float *x)\n"
    "{\n"
    "    float y[6];\n"
    "    for (uint i = 0u; i < 6u; i++) {\n"
    "        float s = b[i];\n"
    "        for (uint k = 0u; k < i; k++) s -= L[i * (i + 1u) / 2u + k] * y[k];\n"
    "        y[i] = s / L[i * (i + 1u) / 2u + i];\n"
    "    }\n"
    "    for (uint ii = 0u; ii < 6u; ii++) {\n"
    "        uint i = 5u - ii;\n"
    "        float s = y[i];\n"
    "        for (uint k = i + 1u; k < 6u; k++) s -= L[k * (k + 1u) / 2u + i] * x[k];\n"
    "        x[i] = s / L[i * (i + 1u) / 2u + i];\n"
    "    }\n"
    "}\n"
    "\n"
    "inline bool od_scaled(thread const OdAcc &A, float lam, thread float *d,\n"
    "                      thread float *L)\n"
    "{\n"
    "    float M[21];\n"
    "    for (uint i = 0u; i < 6u; i++) {\n"
    "        float nii = A.n[i * (i + 1u) / 2u + i];\n"
    "        if (!(nii > 0.0f)) return false;\n"
    "        d[i] = rsqrt(nii);\n"
    "    }\n"
    "    for (uint i = 0u; i < 6u; i++) {\n"
    "        for (uint j = 0u; j <= i; j++) {\n"
    "            uint id = i * (i + 1u) / 2u + j;\n"
    "            M[id] = A.n[id] * d[i] * d[j];\n"
    "        }\n"
    "        M[i * (i + 1u) / 2u + i] = 1.0f + lam;\n"
    "    }\n"
    "    return chol6(M, L);\n"
    "}\n"
    "\n"
    "kernel void astro_od(device const float *guess [[buffer(0)]],\n"
    "                     device const float *obs [[buffer(1)]],\n"
    "                     device const float *stations [[buffer(2)]],\n"
    "                     device float *xout [[buffer(3)]],\n"
    "                     device float *cov [[buffer(4)]],\n"
    "                     device float *stats_out [[buffer(5)]],\n"
    "                     device AstroState *st [[buffer(6)]],\n"
    "                     constant POd &p [[buffer(7)]],\n"
    "                     uint gid [[thread_position_in_grid]],\n"
    "                     uint sid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    const uint sat = gid / 32u;\n"
    "    if (sat >= p.n_batch) return;\n"
    "    device const float *g = guess + (size_t)sat * 6u;\n"
    "    device const float *ob = obs + (size_t)sat * p.n_obs * 6u;\n"
    "    uint err = 0u;\n"
    "    float x[6];\n"
    "    for (uint i = 0u; i < 6u; i++) {\n"
    "        x[i] = g[i];\n"
    "        if (!isfinite(x[i])) err = AS_NF;\n"
    "    }\n"
    "    for (uint k = sid; k < p.n_obs * 6u; k += 32u) {\n"
    "        if (!isfinite(ob[k])) err = AS_NF;\n"
    "    }\n"
    "    err = simd_or(err);\n"
    "    OdScale S;\n"
    "    S.du = sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);\n"
    "    if (err == 0u && !(S.du > 0.0f && isfinite(S.du))) err = AS_RANGE;\n"
    "    float c0 = 0.0f, cost = 0.0f;\n"
    "    uint it = 0u;\n"
    "    bool conv = false;\n"
    "    float cx[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};\n"
    "    float cd[6];\n"
    "    float cl[21];\n"
    "    if (err == 0u) {\n"
    "        S.tu = sqrt(S.du * S.du * S.du / p.mu);\n"
    "        S.vu = S.du / S.tu;\n"
    "        S.om = p.omega * S.tu;\n"
    "        S.th0 = p.theta0;\n"
    "        S.sg0 = p.sig_r / S.du;\n"
    "        S.sg1 = p.sig_rr / S.vu;\n"
    "        S.sg2 = p.sig_ang;\n"
    "        S.types = p.types;\n"
    "        S.n_st = p.n_st;\n"
    "        for (uint i = 0u; i < 3u; i++) {\n"
    "            x[i] /= S.du;\n"
    "            x[i + 3u] /= S.vu;\n"
    "        }\n"
    "        OdAcc A;\n"
    "        err = od_eval(S, x, ob, p.n_obs, stations, sid, A);\n"
    "        if (err == 0u) {\n"
    "            c0 = A.c;\n"
    "            cost = A.c;\n"
    "            float lam = p.lambda0 > 0.0f ? p.lambda0 : 1e-3f;\n"
    "            const float tol = max(p.tol, 1e-6f);\n"
    "            while (it < p.max_iter) {\n"
    "                it++;\n"
    "                float d[6], L[21];\n"
    "                if (!od_scaled(A, lam, d, L)) {\n"
    "                    lam *= 10.0f;\n"
    "                    if (lam > 1e12f) break;\n"
    "                    continue;\n"
    "                }\n"
    "                float rhs[6], y[6], xn[6];\n"
    "                for (uint i = 0u; i < 6u; i++) rhs[i] = d[i] * A.b[i];\n"
    "                chol6_solve(L, rhs, y);\n"
    "                for (uint i = 0u; i < 6u; i++) xn[i] = x[i] + d[i] * y[i];\n"
    "                OdAcc B;\n"
    "                uint en = od_eval(S, xn, ob, p.n_obs, stations, sid, B);\n"
    "                if (en == 0u && B.c < cost) {\n"
    "                    float drop = cost - B.c;\n"
    "                    for (uint i = 0u; i < 6u; i++) x[i] = xn[i];\n"
    "                    A = B;\n"
    "                    cost = B.c;\n"
    "                    lam = max(lam * 0.1f, 1e-12f);\n"
    "                    if (drop <= tol * (cost + drop) || cost <= 1e-30f) {\n"
    "                        conv = true;\n"
    "                        break;\n"
    "                    }\n"
    "                } else {\n"
    "                    if (en == 0u && B.c <= cost * (1.0f + 4e-6f)) {\n"
    "                        conv = true;\n"
    "                        break;\n"
    "                    }\n"
    "                    lam *= 10.0f;\n"
    "                    if (lam > 1e12f) break;\n"
    "                }\n"
    "            }\n"
    "            if (!od_scaled(A, 0.0f, cd, cl)) err = AS_RANGE;\n"
    "        }\n"
    "    }\n"
    "    float sc[6] = {S.du, S.du, S.du, S.vu, S.vu, S.vu};\n"
    "    if (err == 0u) {\n"
    "        for (uint i = 0u; i < 6u; i++) {\n"
    "            cx[i] = x[i] * sc[i];\n"
    "            if (!isfinite(cx[i])) err = AS_NF;\n"
    "        }\n"
    "    }\n"
    "    float col[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};\n"
    "    if (err == 0u && p.has_cov != 0u && sid < 6u) {\n"
    "        float e[6], sol[6];\n"
    "        for (uint i = 0u; i < 6u; i++) e[i] = (i == sid) ? 1.0f : 0.0f;\n"
    "        chol6_solve(cl, e, sol);\n"
    "        float dl = 0.0f, sl = 0.0f;\n"
    "        for (uint i = 0u; i < 6u; i++) {\n"
    "            if (i == sid) {\n"
    "                dl = cd[i];\n"
    "                sl = sc[i];\n"
    "            }\n"
    "        }\n"
    "        for (uint i = 0u; i < 6u; i++) {\n"
    "            col[i] = cd[i] * sol[i] * dl * sc[i] * sl;\n"
    "            if (!isfinite(col[i])) err = AS_NF;\n"
    "        }\n"
    "    }\n"
    "    err = simd_or(err);\n"
    "    if (sid < 6u) {\n"
    "        float xv = 0.0f;\n"
    "        for (uint i = 0u; i < 6u; i++) {\n"
    "            if (i == sid) xv = cx[i];\n"
    "        }\n"
    "        xout[(size_t)sat * 6u + sid] = err == 0u ? xv : 0.0f;\n"
    "        if (p.has_cov != 0u) {\n"
    "            device float *cv = cov + (size_t)sat * 36u;\n"
    "            for (uint i = 0u; i < 6u; i++) {\n"
    "                cv[i * 6u + sid] = err == 0u ? col[i] : 0.0f;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (p.has_stats != 0u && sid < 4u) {\n"
    "        float sv = sid == 0u ? c0 : (sid == 1u ? cost\n"
    "                                     : (sid == 2u ? (float)it\n"
    "                                                   : (conv ? 1.0f : 0.0f)));\n"
    "        stats_out[(size_t)sat * 4u + sid] = err == 0u ? sv : 0.0f;\n"
    "    }\n"
    "    if (sid == 0u) {\n"
    "        if (err != 0u) {\n"
    "            atomic_fetch_or_explicit(&st->err, err, memory_order_relaxed);\n"
    "        } else {\n"
    "            if (!conv) {\n"
    "                atomic_fetch_add_explicit(&st->cnt_lo, 1u, memory_order_relaxed);\n"
    "            }\n"
    "            if (p.stats != 0u) {\n"
    "                atomic_fetch_max_explicit(&st->mx0, as_type<uint>(cost),\n"
    "                                          memory_order_relaxed);\n"
    "                atomic_fetch_max_explicit(&st->mx1, as_type<uint>((float)it),\n"
    "                                          memory_order_relaxed);\n"
    "                atomic_fetch_max_explicit(&st->mx2, as_type<uint>(c0),\n"
    "                                          memory_order_relaxed);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    ;

// ---------------------------------------------------------------------------
// Host mirrors of the MSL parameter blocks
// ---------------------------------------------------------------------------

typedef struct gpu_astro_state {
    uint32_t err;
    uint32_t cnt_lo;
    uint32_t cnt_hi;
    uint32_t cnt2;
    uint32_t mx[4];
    uint32_t mn[2];
    uint32_t pad[2];
} gpu_astro_state;

typedef struct p_kep {
    uint32_t n, stm, stats, pad0;
    float mu, sqmu, pad1, pad2;
} p_kep;

typedef struct p_prop {
    uint32_t n, n_steps, rk4, flags;
    uint32_t stats, pad0, pad1, pad2;
    float dt, mu, r_eq, j2, j3, j4, c22, s22;
    float omega, rho0, h0, inv_h, min_r, th_base, th_step_hi, th_step_lo;
    float f22, t_end, pad3, pad4;
} p_prop;

typedef struct p_lam {
    uint32_t n, revs, flags, stats;
    float mu, pad0, pad1, pad2;
} p_lam;

typedef struct p_conj {
    uint32_t np, nc, n_obj, k;
    uint32_t cap, has_psig, has_csig, stats;
    float mu, sqmu, dtk, thr, hbr, sigma, pad0, pad1;
} p_conj;

typedef struct p_od {
    uint32_t n_batch, n_obs, n_st, max_iter;
    uint32_t types, has_cov, has_stats, stats;
    float mu, omega, theta0, sig_r, sig_rr, sig_ang, lambda0, tol;
} p_od;

typedef struct p_sum {
    uint32_t op, pad0, pad1, pad2;
} p_sum;

enum {
    ASTRO_OP_KEPLER = 0,
    ASTRO_OP_PROP = 1,
    ASTRO_OP_LAMBERT = 2,
    ASTRO_OP_CONJ = 3,
    ASTRO_OP_OD = 4,
    ASTRO_OP_COUNT = 5
};

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range4(id<MTLBuffer> buf, size_t off, size_t bytes)
{
    if (buf == nil || (off & 3u) != 0u) return 0;
    if (off > buf.length || bytes > buf.length - off) return 0;
    return 1;
}

typedef struct mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} mtl_range;

static inline int mtl_ranges_overlap(mtl_range a, mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const mtl_range *outs, size_t n_outs,
                              const mtl_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].buf == nil || outs[i].len == 0u) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (mtl_ranges_overlap(outs[i], outs[j])) return 1;
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (mtl_ranges_overlap(outs[i], ins[j])) return 1;
        }
    }
    return 0;
}

static inline bm_status check_pso_tg(id<MTLComputePipelineState> pso,
                                     NSUInteger want)
{
    if (pso == nil || pso.maxTotalThreadsPerThreadgroup < want) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
}

// Widest multiple of 32 up to want that the pipeline accepts.
static inline NSUInteger pso_width(id<MTLComputePipelineState> pso,
                                   NSUInteger want)
{
    NSUInteger w = pso.maxTotalThreadsPerThreadgroup;
    if (w > want) w = want;
    return w & ~(NSUInteger)31u;
}

static uint64_t gcd_u64(uint64_t a, uint64_t b)
{
    while (b != 0ull) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static uint64_t cacheline_step_u64(uint64_t item_bytes)
{
    uint64_t r = item_bytes & 127ull;
    if (r == 0ull) return 1ull;
    return 128ull / gcd_u64(r, 128ull);
}

static uint64_t lcm_u64(uint64_t a, uint64_t b)
{
    return a / gcd_u64(a, b) * b;
}

static uint64_t mix_key(uint64_t a, uint64_t b, uint64_t c, uint64_t d)
{
    uint64_t h = a * 0x9e3779b97f4a7c15ull;
    h ^= (b + 0xbf58476d1ce4e5b9ull + (h << 6) + (h >> 2));
    h ^= (c + 0x94d049bb133111ebull + (h << 6) + (h >> 2));
    h ^= (d + 0x517cc1b727220a95ull + (h << 6) + (h >> 2));
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27;
    return h == 0ull ? 1ull : h;
}

static inline uint64_t f32_bits(float v)
{
    uint32_t b = 0u;
    memcpy(&b, &v, sizeof b);
    return b;
}

static inline float state_f32(uint32_t bits)
{
    float v;
    memcpy(&v, &bits, sizeof v);
    return v;
}

// ---------------------------------------------------------------------------
// Per-device pipeline cache
// ---------------------------------------------------------------------------

typedef struct astro_gpu_cache {
    __unsafe_unretained id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLBuffer> gl64;
    id<MTLBuffer> ro_dummy;
    id<MTLComputePipelineState> init;
    id<MTLComputePipelineState> zero_u32;
    id<MTLComputePipelineState> summary;
    id<MTLComputePipelineState> kepler;
    id<MTLComputePipelineState> propagate;
    id<MTLComputePipelineState> lambert;
    id<MTLComputePipelineState> conj_ephem;
    id<MTLComputePipelineState> conj_spheres;
    id<MTLComputePipelineState> conj_screen;
    id<MTLComputePipelineState> conj_finalize;
    id<MTLComputePipelineState> od;
} astro_gpu_cache;

static pthread_mutex_t g_astro_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static astro_gpu_cache *g_astro_caches[8];
static size_t g_astro_cache_count = 0u;

static void free_astro_cache(astro_gpu_cache *c)
{
    if (c == NULL) return;
    c->lib = nil;
    c->gl64 = nil;
    c->ro_dummy = nil;
    c->init = nil;
    c->zero_u32 = nil;
    c->summary = nil;
    c->kepler = nil;
    c->propagate = nil;
    c->lambert = nil;
    c->conj_ephem = nil;
    c->conj_spheres = nil;
    c->conj_screen = nil;
    c->conj_finalize = nil;
    c->od = nil;
    free(c);
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            char *msg, size_t msz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        if (msg && msz > 0u) {
            snprintf(msg, msz, "missing Metal function %s", name.UTF8String);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg && msz > 0u) {
        snprintf(msg, msz, "pipeline %s failed: %s", name.UTF8String,
                 err ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static astro_gpu_cache *get_or_build_cache(id<MTLDevice> dev, char *msg,
                                           size_t msz)
{
    pthread_mutex_lock(&g_astro_cache_lock);
    for (size_t i = 0u; i < g_astro_cache_count; i++) {
        if (g_astro_caches[i] != NULL && g_astro_caches[i]->dev == dev) {
            astro_gpu_cache *hit = g_astro_caches[i];
            pthread_mutex_unlock(&g_astro_cache_lock);
            return hit;
        }
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib =
        [dev newLibraryWithSource:[NSString stringWithUTF8String:k_astro_msl]
                          options:opts
                            error:&err];
    if (lib == nil) {
        if (msg && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err ? err.localizedDescription.UTF8String : "unknown");
        }
        pthread_mutex_unlock(&g_astro_cache_lock);
        return NULL;
    }
    astro_gpu_cache *c = (astro_gpu_cache *)calloc(1u, sizeof *c);
    if (c == NULL) {
        set_msg(msg, msz, "out of memory for astro GPU cache");
        pthread_mutex_unlock(&g_astro_cache_lock);
        return NULL;
    }
    c->dev = dev;
    c->lib = lib;
    c->gl64 = [dev newBufferWithLength:64u * 2u * sizeof(float)
                               options:MTLResourceStorageModeShared];
    c->ro_dummy = [dev newBufferWithLength:64u
                                   options:MTLResourceStorageModeShared];
    if (c->gl64 == nil || c->ro_dummy == nil) {
        free_astro_cache(c);
        set_msg(msg, msz, "failed to allocate astro constant buffers");
        pthread_mutex_unlock(&g_astro_cache_lock);
        return NULL;
    }
    memset(c->ro_dummy.contents, 0, 64u);
    const double *gx = NULL, *gw = NULL;
    bm_astro_gauss_legendre64(&gx, &gw);
    float *gl = (float *)c->gl64.contents;
    for (uint32_t i = 0u; i < 64u; i++) {
        gl[2u * i] = (float)gx[i];
        gl[2u * i + 1u] = (float)gw[i];
    }
    c->init = make_pso(dev, lib, @"astro_init", msg, msz);
    c->zero_u32 = make_pso(dev, lib, @"astro_zero_u32", msg, msz);
    c->summary = make_pso(dev, lib, @"astro_summary", msg, msz);
    c->kepler = make_pso(dev, lib, @"astro_kepler", msg, msz);
    c->propagate = make_pso(dev, lib, @"astro_propagate", msg, msz);
    c->lambert = make_pso(dev, lib, @"astro_lambert", msg, msz);
    c->conj_ephem = make_pso(dev, lib, @"astro_conj_ephem", msg, msz);
    c->conj_spheres = make_pso(dev, lib, @"astro_conj_spheres", msg, msz);
    c->conj_screen = make_pso(dev, lib, @"astro_conj_screen", msg, msz);
    c->conj_finalize = make_pso(dev, lib, @"astro_conj_finalize", msg, msz);
    c->od = make_pso(dev, lib, @"astro_od", msg, msz);
    if (!c->init || !c->zero_u32 || !c->summary || !c->kepler ||
        !c->propagate || !c->lambert || !c->conj_ephem || !c->conj_spheres ||
        !c->conj_screen || !c->conj_finalize || !c->od) {
        free_astro_cache(c);
        pthread_mutex_unlock(&g_astro_cache_lock);
        return NULL;
    }
    if (g_astro_cache_count < 8u) g_astro_caches[g_astro_cache_count++] = c;
    pthread_mutex_unlock(&g_astro_cache_lock);
    return c;
}

// ---------------------------------------------------------------------------
// Per-slot MTLSharedEvent-gated scratch pool
// ---------------------------------------------------------------------------

enum {
    AS_SC_EPH = 0,
    AS_SC_SPH = 1,
    AS_SC_APS = 2,
    AS_SC_DUMMY_W = 3,
    AS_SC_PRIV_CNT = 4
};

@interface BmAstroScratch : NSObject {
@public
    id<MTLBuffer> _priv[AS_SC_PRIV_CNT];
    id<MTLBuffer> _state;
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic) uint64_t doneSig;
@end

@implementation BmAstroScratch
@end

static int ensure_priv(BmAstroScratch *sc, id<MTLDevice> dev, int idx,
                       size_t bytes)
{
    if (bytes == 0u) bytes = 64u;
    if (sc->_priv[idx] != nil && sc->_priv[idx].length >= bytes) return 1;
    sc->_priv[idx] = nil;
    sc->_priv[idx] = [dev newBufferWithLength:bytes
                                      options:MTLResourceStorageModePrivate];
    return sc->_priv[idx] != nil;
}

static int ensure_state(BmAstroScratch *sc, id<MTLDevice> dev)
{
    if (sc->_state != nil) return 1;
    sc->_state = [dev newBufferWithLength:64u
                                  options:MTLResourceStorageModeShared];
    return sc->_state != nil;
}

@interface BmAstroScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmAstroScratch *> *_slots;
}
- (BmAstroScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmAstroScratch *)sc;
@end

@implementation BmAstroScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [[NSMutableArray alloc] initWithCapacity:8u];
    }
    return self;
}
- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}
- (BmAstroScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmAstroScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmAstroScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmAstroScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmAstroScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Handle lifecycle and adaptive per-shape split calibration
// ---------------------------------------------------------------------------

typedef struct astro_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double wall_ns[3];
    uint32_t decide;
} astro_hetero_state;

enum { ASTRO_PATH_CPU = 0, ASTRO_PATH_GPU = 1, ASTRO_PATH_SPLIT = 2 };

struct bm_gpu_astro {
    bm_astro_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    astro_gpu_cache *cache;
    BmAstroScratch *sync_scratch;
    BmAstroScratchPool *encode_pool;
    float user_split_frac;
    astro_hetero_state hetero[ASTRO_OP_COUNT];
    pthread_mutex_t lock;
};

static bm_status wait_event_spin(bm_gpu_astro *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + ASTRO_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_astro *eng,
                                        id<MTLCommandBuffer> cb, int force_ts,
                                        double *gpu_ns_out, uint64_t *t_done)
{
    const uint64_t sig = ++eng->signal;
    [cb encodeSignalEvent:eng->event value:sig];
    [cb commit];
    bm_status st = wait_event_spin(eng, sig);
    if (t_done != NULL) *t_done = bm_cpu_now_ns();
    // The event returns the call as soon as the GPU is done. GPU timestamps
    // are only valid once the buffer completes, which can lag by a wake-up.
    if (st == BM_OK && (force_ts || gpu_ns_out != NULL)) {
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return BM_ERR_GPU;
        if (gpu_ns_out != NULL) {
            const CFTimeInterval gs = cb.GPUStartTime;
            const CFTimeInterval ge = cb.GPUEndTime;
            *gpu_ns_out += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        }
        return BM_OK;
    }
    if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
        return BM_ERR_GPU;
    }
    return st;
}

static inline bm_status err_to_status(uint32_t e)
{
    if ((e & ASTRO_ERR_NF) != 0u) return BM_ERR_NONFINITE;
    if ((e & ASTRO_ERR_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline bm_status merge_status(bm_status a, bm_status b)
{
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) {
        return BM_ERR_NONFINITE;
    }
    if (a != BM_OK && a != BM_ERR_RANGE) return a;
    if (b != BM_OK && b != BM_ERR_RANGE) return b;
    return (a == BM_ERR_RANGE || b == BM_ERR_RANGE) ? BM_ERR_RANGE : BM_OK;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * ASTRO_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = ASTRO_HETERO_RATE_WEIGHT * cur +
                (1.0 - ASTRO_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > ASTRO_HETERO_OH_CAP_NS) ns = ASTRO_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

// Recent wall time of one path. The path in use keeps a moving average of
// its last few calls; a probe of the other path replaces that path's value,
// so the two numbers compared after a probe come from adjacent calls and see
// the same GPU clock.
static void update_wall(double *slot, uint64_t ns, int probe)
{
    if (ns == 0ull) return;
    if (*slot <= 0.0 || probe) {
        *slot = (double)ns;
    } else {
        *slot = ASTRO_HETERO_WALL_WEIGHT * (double)ns +
                (1.0 - ASTRO_HETERO_WALL_WEIGHT) * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_astro *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    astro_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < ASTRO_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

// GPU share of the next call: 0 runs it on the CPU, 1 on the GPU alone. The
// rate model gives the balanced share. Below MIN_FRAC or above MAX_FRAC a
// split saves too little to pay for itself, so the call runs on one side.
// Inside that range the model can still lose: a small slice runs the CPU
// pool below its full rate and the GPU below full occupancy. Every fourth
// calibration call therefore runs the faster side alone. The choice between
// that side and the split is made at the end of calibration and again after
// each probe of the path not in use: the split must be faster by SPLIT_GAIN.
// A split in use probes the single side every SOLO_PROBE calls; a single side
// in use probes the split every 64th call.
static double hetero_choose_frac(bm_gpu_astro *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    astro_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = init_frac;
        return init_frac;
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0 && total_work > 0.0) {
        const double num = total_work / tr->cpu_rate - tr->gpu_launch_ns;
        const double den =
            total_work * (1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate);
        double f = (den > 0.0) ? (num / den) : init_frac;
        if (!(f >= ASTRO_HETERO_MIN_FRAC)) {
            tr->gpu_frac = tr->recal != 0u ? ASTRO_HETERO_MIN_FRAC : 0.0;
            return tr->gpu_frac;
        }
        if (f > ASTRO_HETERO_MAX_FRAC) {
            tr->gpu_frac = tr->recal != 0u ? ASTRO_HETERO_MAX_FRAC : 1.0;
            return tr->gpu_frac;
        }
        const int gpu_side = f >= 0.5;
        const double solo = gpu_side ? 1.0 : 0.0;
        const double solo_wall =
            tr->wall_ns[gpu_side ? ASTRO_PATH_GPU : ASTRO_PATH_CPU];
        const double split_wall = tr->wall_ns[ASTRO_PATH_SPLIT];
        int steady_solo = tr->gpu_frac <= 0.0 || tr->gpu_frac >= 1.0;
        if (tr->calls < ASTRO_HETERO_CAL_CALLS) {
            if ((tr->calls & 3u) == 3u) return solo;
            tr->gpu_frac = f;
            return f;
        }
        if (tr->decide != 0u) {
            tr->decide = 0u;
            steady_solo = solo_wall > 0.0 && split_wall > 0.0 &&
                          solo_wall <= ASTRO_HETERO_SPLIT_GAIN * split_wall;
            if (!steady_solo) tr->gpu_frac = f;
        } else if (steady_solo ? tr->recal != 0u
                               : (tr->calls % ASTRO_HETERO_SOLO_PROBE) ==
                                     ASTRO_HETERO_SOLO_PROBE - 1u) {
            return steady_solo ? f : solo;
        }
        if (steady_solo) {
            tr->gpu_frac = solo;
            return solo;
        }
        if (fabs(f - tr->gpu_frac) >= ASTRO_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
        return tr->gpu_frac;
    }
    return tr->gpu_frac > 0.0 ? tr->gpu_frac : init_frac;
}

static uint64_t measure_gpu_launch_ns(id<MTLCommandBuffer> cb, uint64_t wall,
                                      uint64_t gns, uint64_t cpu_ns)
{
    if (wall > cpu_ns + 5000ull && wall > gns) return wall - gns;
    if (cb.GPUStartTime > cb.kernelStartTime && cb.kernelStartTime > 0.0) {
        const double d = (cb.GPUStartTime - cb.kernelStartTime) * 1e9;
        if (d > 0.0 && d < (double)ASTRO_HETERO_OH_CAP_NS) return (uint64_t)d;
    }
    return 20000ull;
}

static void hetero_record(bm_gpu_astro *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns, int used_wait_ts,
                          int path, uint64_t wall_ns)
{
    if (eng->user_split_frac > 0.0f) return;
    astro_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    const int steady_solo = tr->gpu_frac <= 0.0 || tr->gpu_frac >= 1.0;
    const int probe = tr->calls < ASTRO_HETERO_CAL_CALLS
                          ? path != ASTRO_PATH_SPLIT
                          : (path == ASTRO_PATH_SPLIT) == steady_solo;
    update_wall(&tr->wall_ns[path], wall_ns, probe);
    if (probe || tr->calls + 1u == ASTRO_HETERO_CAL_CALLS) tr->decide = 1u;
    if (used_wait_ts && gpu_ns > 0ull) {
        update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
        if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
    }
    tr->calls++;
    tr->recal = (tr->calls > 0u && (tr->calls & 63u) == 0u) ? 1u : 0u;
}

static uint32_t choose_hetero_gpu_items(uint32_t total, double frac,
                                        uint64_t step)
{
    if (step == 0ull) step = 1ull;
    if (frac <= 0.0 || (uint64_t)total < step + 1ull) return 0u;
    uint64_t max_gpu = ((uint64_t)total - 1ull) / step * step;
    if (max_gpu < step) return 0u;
    uint64_t raw = (uint64_t)llround((double)total * frac);
    uint64_t g = ((raw + step / 2ull) / step) * step;
    if (g < step) g = step;
    if (g > max_gpu) g = max_gpu;
    return (uint32_t)g;
}

static void finish_encode_scratch(bm_gpu_astro *eng, id<MTLCommandBuffer> cb,
                                  BmAstroScratch *sc, bm_status st)
{
    if (st == BM_OK) {
        uint64_t next_sig = sc.doneSig + 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        sc.doneSig = next_sig;
    }
    [eng->encode_pool recycle:sc];
}

bm_status bm_gpu_astro_create(void *device, void *queue, bm_astro_mode mode,
                              bm_gpu_astro **out, char *message,
                              size_t message_size)
{
    if (out == NULL || mode < BM_ASTRO_AUTO || mode > BM_ASTRO_HETERO) {
        set_msg(message, message_size, "invalid bm_gpu_astro_create arguments");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size,
                    "command queue device does not match device");
            return BM_ERR_ARG;
        }
        if (dev == nil && q != nil) dev = q.device;
        if (dev == nil) {
            dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                set_msg(message, message_size, "no Metal device available");
                return BM_ERR_METAL;
            }
        }
        if (q == nil) {
            q = [dev newCommandQueue];
            if (q == nil) {
                set_msg(message, message_size,
                        "failed to create Metal command queue");
                return BM_ERR_METAL;
            }
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        if (ev == nil) {
            set_msg(message, message_size,
                    "failed to create Metal shared event");
            return BM_ERR_METAL;
        }
        astro_gpu_cache *cache = get_or_build_cache(dev, message, message_size);
        if (cache == NULL) return BM_ERR_METAL;
        bm_gpu_astro *eng = (bm_gpu_astro *)calloc(1u, sizeof *eng);
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory for bm_gpu_astro");
            return BM_ERR_MEMORY;
        }
        eng->mode = mode;
        eng->dev = dev;
        eng->queue = q;
        eng->event = ev;
        eng->cache = cache;
        eng->sync_scratch = [[BmAstroScratch alloc] init];
        eng->encode_pool = [[BmAstroScratchPool alloc] init];
        if (eng->sync_scratch == nil || eng->encode_pool == nil ||
            !ensure_state(eng->sync_scratch, dev)) {
            eng->dev = nil;
            eng->queue = nil;
            eng->event = nil;
            eng->sync_scratch = nil;
            eng->encode_pool = nil;
            free(eng);
            set_msg(message, message_size, "out of memory for astro scratch");
            return BM_ERR_MEMORY;
        }
        pthread_mutex_init(&eng->lock, NULL);
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_astro_free(bm_gpu_astro *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        ctx->sync_scratch = nil;
        ctx->encode_pool = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_astro_set_split(bm_gpu_astro *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac) || gpu_frac < 0.0f || gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Operation records shared by the encoders, the CPU ranges, and the split
// ---------------------------------------------------------------------------

typedef struct astro_call {
    int op;
    const void *desc;
    __unsafe_unretained id<MTLBuffer> buf[8];
    size_t off[8];
    uint32_t n;
} astro_call;

// Buffer slots per operation (same order as the public argument lists):
//   kepler:  0 state_in, 1 dt, 2 state_out, 3 stm_out
//   prop:    0 state_in, 1 bc, 2 state_out
//   lambert: 0 r1, 1 r2, 2 tof, 3 v1_out, 4 v2_out
//   conj:    0 primary, 1 catalog, 2 primary_sigma, 3 catalog_sigma,
//            4 event_count, 5 event_index, 6 event_data
//   od:      0 x0_guess, 1 obs, 2 stations, 3 x0_out, 4 cov_out,
//            5 stats_out

static double call_item_work(const astro_call *c)
{
    switch (c->op) {
    case ASTRO_OP_KEPLER:
        return c->buf[3] != nil ? 1500.0 : 400.0;
    case ASTRO_OP_PROP: {
        const bm_astro_propagate_desc *d =
            (const bm_astro_propagate_desc *)c->desc;
        double per = 40.0;
        if (d->j2 != 0.0f || d->j3 != 0.0f || d->j4 != 0.0f) per += 40.0;
        if (d->c22 != 0.0f || d->s22 != 0.0f) per += 50.0;
        if (d->rho0 > 0.0f) per += 40.0;
        int rk4 = d->integrator == BM_ASTRO_INTEG_RK4 || d->rho0 > 0.0f;
        return per * (rk4 ? 4.0 : 3.0) * (double)d->n_steps;
    }
    case ASTRO_OP_LAMBERT:
        return 1200.0 *
               (1.0 + (double)((const bm_astro_lambert_desc *)c->desc)->revs);
    case ASTRO_OP_OD: {
        const bm_astro_od_desc *d = (const bm_astro_od_desc *)c->desc;
        return 1800.0 * (double)d->n_obs * (double)(d->max_iter + 1u);
    }
    default: {
        const bm_astro_conjunction_desc *d =
            (const bm_astro_conjunction_desc *)c->desc;
        return (double)d->n_catalog * (double)d->n_intervals * 12.0 +
               ((double)d->n_catalog / (double)d->n_primary + 1.0) *
                   (double)(d->n_intervals + 1u) * 400.0;
    }
    }
}

// Work above which AUTO places the call on the GPU. Operations that were not
// measured keep the shared constant, so their routing does not move.
static double call_auto_min_work(const astro_call *c)
{
    switch (c->op) {
    case ASTRO_OP_KEPLER:
        return ASTRO_AUTO_KEPLER_MIN_WORK;
    case ASTRO_OP_PROP: {
        const bm_astro_propagate_desc *d =
            (const bm_astro_propagate_desc *)c->desc;
        const double steps =
            d->n_steps > 1u ? (double)(d->n_steps - 1u) : 0.0;
        return ASTRO_AUTO_PROP_MIN_WORK +
               ASTRO_AUTO_PROP_STEP_WORK * steps;
    }
    default:
        return (double)ASTRO_AUTO_MIN_GPU_WORK;
    }
}

static uint64_t call_shape_key(const astro_call *c)
{
    switch (c->op) {
    case ASTRO_OP_KEPLER: {
        const bm_astro_kepler_desc *d = (const bm_astro_kepler_desc *)c->desc;
        return mix_key((uint64_t)d->n | ((uint64_t)(c->buf[3] != nil) << 32),
                       f32_bits(d->mu), 0x4B45ull, 0ull);
    }
    case ASTRO_OP_PROP: {
        const bm_astro_propagate_desc *d =
            (const bm_astro_propagate_desc *)c->desc;
        uint64_t terms = (uint64_t)(d->j2 != 0.0f) |
                         ((uint64_t)(d->j3 != 0.0f) << 1) |
                         ((uint64_t)(d->j4 != 0.0f) << 2) |
                         ((uint64_t)(d->c22 != 0.0f || d->s22 != 0.0f) << 3) |
                         ((uint64_t)(d->rho0 > 0.0f) << 4) |
                         ((uint64_t)d->integrator << 8);
        return mix_key((uint64_t)d->n | ((uint64_t)d->n_steps << 32), terms,
                       f32_bits(d->dt) | (f32_bits(d->mu) << 32), 0x5052ull);
    }
    case ASTRO_OP_LAMBERT: {
        const bm_astro_lambert_desc *d = (const bm_astro_lambert_desc *)c->desc;
        return mix_key((uint64_t)d->n | ((uint64_t)d->revs << 32),
                       (uint64_t)d->flags, f32_bits(d->mu), 0x4C41ull);
    }
    default: {
        const bm_astro_od_desc *d = (const bm_astro_od_desc *)c->desc;
        return mix_key((uint64_t)d->n_batch | ((uint64_t)d->n_obs << 32),
                       (uint64_t)d->n_stations | ((uint64_t)d->max_iter << 32),
                       (uint64_t)d->flags | ((uint64_t)(c->buf[4] != nil) << 8) |
                           ((uint64_t)(c->buf[5] != nil) << 9),
                       f32_bits(d->tol) | (f32_bits(d->lambda0) << 32));
    }
    }
}

// Output item bytes per operation, for 128-byte disjoint split boundaries.
static uint64_t call_split_step(const astro_call *c)
{
    switch (c->op) {
    case ASTRO_OP_KEPLER:
        return lcm_u64(cacheline_step_u64(24u), cacheline_step_u64(144u));
    case ASTRO_OP_PROP:
        return cacheline_step_u64(24u);
    case ASTRO_OP_LAMBERT:
        return cacheline_step_u64(12u);
    default:
        return lcm_u64(lcm_u64(cacheline_step_u64(24u),
                               cacheline_step_u64(144u)),
                       cacheline_step_u64(16u));
    }
}

// Converts the shared GPU state to the per-op stats layout of the CPU ranges.
static void state_to_stats(int op, const gpu_astro_state *s, double *out)
{
    const double x0 = (double)state_f32(s->mx[0]);
    const double x1 = (double)state_f32(s->mx[1]);
    const double x2 = (double)state_f32(s->mx[2]);
    const double x3 = (double)state_f32(s->mx[3]);
    const double n0 = (double)state_f32(s->mn[0]);
    const double cnt = (double)s->cnt_lo + 4294967296.0 * (double)s->cnt_hi;
    switch (op) {
    case ASTRO_OP_KEPLER:
        out[0] = x0;
        out[1] = x1;
        out[2] = x3;
        out[3] = x2;
        break;
    case ASTRO_OP_PROP:
        out[0] = x0;
        out[1] = x1;
        out[2] = n0;
        out[3] = 0.0;
        break;
    case ASTRO_OP_LAMBERT:
        out[0] = x0;
        out[1] = x1;
        out[2] = x2;
        out[3] = cnt;
        break;
    default:
        out[0] = x2;
        out[1] = x0;
        out[2] = x1;
        out[3] = cnt;
        break;
    }
}

static void merge_stats(int op, double *a, const double *b)
{
    for (int i = 0; i < 4; i++) {
        if (op == ASTRO_OP_PROP && i == 2) {
            a[i] = fmin(a[i], b[i]);
        } else if ((op == ASTRO_OP_LAMBERT || op == ASTRO_OP_OD) && i == 3) {
            a[i] += b[i];
        } else {
            a[i] = fmax(a[i], b[i]);
        }
    }
}

static int info_on_status(int op, bm_status st)
{
    return st == BM_OK || (op == ASTRO_OP_LAMBERT && st == BM_ERR_RANGE);
}

static bm_status fill_info(int op, const double *s, double gpu_ns, void *info)
{
    if (info == NULL) return BM_OK;
    const int prop_inf = op == ASTRO_OP_PROP && isinf(s[2]) && s[2] > 0.0;
    for (int i = 0; i < 4; i++) {
        if (!isfinite(s[i]) && !(prop_inf && i == 2)) return BM_ERR_NONFINITE;
    }
    switch (op) {
    case ASTRO_OP_KEPLER: {
        bm_astro_kepler_info *k = (bm_astro_kepler_info *)info;
        k->max_lagrange_residual = s[0];
        k->max_energy_drift = s[1];
        k->max_momentum_drift = s[2];
        k->max_iterations = (uint32_t)s[3];
        k->pad0 = 0u;
        k->gpu_ns = gpu_ns;
        break;
    }
    case ASTRO_OP_PROP: {
        bm_astro_propagate_info *k = (bm_astro_propagate_info *)info;
        k->max_energy_drift = s[0];
        k->max_hz_drift = s[1];
        k->min_radius = s[2];
        k->gpu_ns = gpu_ns;
        break;
    }
    case ASTRO_OP_LAMBERT: {
        bm_astro_lambert_info *k = (bm_astro_lambert_info *)info;
        k->max_iterations = (uint32_t)s[0];
        k->failed = (uint32_t)s[3];
        k->max_v1 = s[1];
        k->max_v2 = s[2];
        k->gpu_ns = gpu_ns;
        break;
    }
    default: {
        bm_astro_od_info *k = (bm_astro_od_info *)info;
        k->max_initial_cost = s[0];
        k->max_final_cost = s[1];
        k->max_iterations = (uint32_t)s[2];
        k->not_converged = (uint32_t)s[3];
        k->gpu_ns = gpu_ns;
        break;
    }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Encoders
// ---------------------------------------------------------------------------

static void enc_init_state(id<MTLComputeCommandEncoder> enc,
                           astro_gpu_cache *c, id<MTLBuffer> st_b)
{
    [enc setComputePipelineState:c->init];
    [enc setBuffer:st_b offset:0u atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
}

static void enc_summary(id<MTLComputeCommandEncoder> enc, astro_gpu_cache *c,
                        id<MTLBuffer> st_b, id<MTLBuffer> sum_b,
                        size_t sum_off, uint32_t op)
{
    p_sum sp = {op, 0u, 0u, 0u};
    [enc setComputePipelineState:c->summary];
    [enc setBuffer:st_b offset:0u atIndex:0];
    [enc setBuffer:sum_b offset:sum_off atIndex:1];
    [enc setBytes:&sp length:sizeof sp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
}

static bm_status check_common_psos(astro_gpu_cache *c, int with_summary)
{
    bm_status st;
    if ((st = check_pso_tg(c->init, 32u)) != BM_OK) return st;
    if (with_summary && (st = check_pso_tg(c->summary, 32u)) != BM_OK) {
        return st;
    }
    return BM_OK;
}

static bm_status encode_op(bm_gpu_astro *eng, id<MTLCommandBuffer> cb,
                           BmAstroScratch *sc, const astro_call *call,
                           uint32_t count, int need_stats,
                           id<MTLBuffer> sum_b, size_t sum_off)
{
    astro_gpu_cache *c = eng->cache;
    bm_status st = check_common_psos(c, sum_b != nil);
    if (st != BM_OK) return st;
    if (!ensure_state(sc, eng->dev) ||
        !ensure_priv(sc, eng->dev, AS_SC_DUMMY_W, 256u)) {
        return BM_ERR_MEMORY;
    }
    const uint32_t stats = (need_stats || sum_b != nil) ? 1u : 0u;
    id<MTLBuffer> st_b = sc->_state;
    id<MTLBuffer> dummy_w = sc->_priv[AS_SC_DUMMY_W];

    if (call->op == ASTRO_OP_KEPLER) {
        const bm_astro_kepler_desc *d = (const bm_astro_kepler_desc *)call->desc;
        const NSUInteger tw = pso_width(c->kepler, ASTRO_TG);
        if (tw == 0u || (st = check_pso_tg(c->kepler, tw)) != BM_OK) {
            return BM_ERR_UNSUPPORTED;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        enc_init_state(enc, c, st_b);
        p_kep kp = {count, call->buf[3] != nil ? 1u : 0u, stats, 0u,
                    d->mu, sqrtf(d->mu), 0.0f, 0.0f};
        [enc setComputePipelineState:c->kepler];
        [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0];
        [enc setBuffer:call->buf[1] offset:call->off[1] atIndex:1];
        [enc setBuffer:call->buf[2] offset:call->off[2] atIndex:2];
        [enc setBuffer:(call->buf[3] != nil ? call->buf[3] : dummy_w)
                offset:(call->buf[3] != nil ? call->off[3] : 0u)
               atIndex:3];
        [enc setBuffer:st_b offset:0u atIndex:4];
        [enc setBytes:&kp length:sizeof kp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((count + tw - 1u) / tw, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tw, 1u, 1u)];
        if (sum_b != nil) enc_summary(enc, c, st_b, sum_b, sum_off, 0u);
        [enc endEncoding];
        return BM_OK;
    }

    if (call->op == ASTRO_OP_PROP) {
        const bm_astro_propagate_desc *d =
            (const bm_astro_propagate_desc *)call->desc;
        const NSUInteger tw = pso_width(c->propagate, ASTRO_PROP_TG);
        if (tw == 0u || (st = check_pso_tg(c->propagate, tw)) != BM_OK) {
            return BM_ERR_UNSUPPORTED;
        }
        const int drag = d->rho0 > 0.0f;
        const double turns = (double)d->omega * (double)d->dt /
                             6.28318530717958647692528676655900577;
        double base = (double)d->theta0 / 6.28318530717958647692528676655900577;
        base -= floor(base);
        double t_end = turns * (double)d->n_steps;
        p_prop pp;
        memset(&pp, 0, sizeof pp);
        pp.n = count;
        pp.n_steps = d->n_steps;
        pp.rk4 = (d->integrator == BM_ASTRO_INTEG_RK4 || drag) ? 1u : 0u;
        pp.flags = ((d->j2 != 0.0f || d->j3 != 0.0f || d->j4 != 0.0f) ? 1u : 0u) |
                   ((d->c22 != 0.0f || d->s22 != 0.0f) ? 2u : 0u) |
                   (drag ? 4u : 0u);
        pp.stats = stats;
        pp.dt = d->dt;
        pp.mu = d->mu;
        pp.r_eq = d->r_eq;
        pp.j2 = d->j2;
        pp.j3 = d->j3;
        pp.j4 = d->j4;
        pp.c22 = d->c22;
        pp.s22 = d->s22;
        pp.omega = d->omega;
        pp.rho0 = d->rho0;
        pp.h0 = d->h0;
        pp.inv_h = drag ? 1.0f / d->scale_h : 0.0f;
        pp.min_r = 0.5f * d->r_eq;
        pp.th_base = (float)base;
        pp.th_step_hi = (float)turns;
        pp.th_step_lo = (float)(turns - (double)pp.th_step_hi);
        pp.f22 = 3.0f * d->mu * d->r_eq * d->r_eq;
        pp.t_end = (float)(t_end - floor(t_end));
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        enc_init_state(enc, c, st_b);
        [enc setComputePipelineState:c->propagate];
        [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0];
        [enc setBuffer:(drag ? call->buf[1] : c->ro_dummy)
                offset:(drag ? call->off[1] : 0u)
               atIndex:1];
        [enc setBuffer:call->buf[2] offset:call->off[2] atIndex:2];
        [enc setBuffer:st_b offset:0u atIndex:3];
        [enc setBytes:&pp length:sizeof pp atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((count + tw - 1u) / tw, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tw, 1u, 1u)];
        if (sum_b != nil) enc_summary(enc, c, st_b, sum_b, sum_off, 1u);
        [enc endEncoding];
        return BM_OK;
    }

    if (call->op == ASTRO_OP_LAMBERT) {
        const bm_astro_lambert_desc *d =
            (const bm_astro_lambert_desc *)call->desc;
        const NSUInteger tw = pso_width(c->lambert, ASTRO_TG);
        if (tw == 0u || (st = check_pso_tg(c->lambert, tw)) != BM_OK) {
            return BM_ERR_UNSUPPORTED;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        enc_init_state(enc, c, st_b);
        p_lam lp = {count, d->revs, d->flags, stats, d->mu, 0.0f, 0.0f, 0.0f};
        [enc setComputePipelineState:c->lambert];
        for (int i = 0; i < 5; i++) {
            [enc setBuffer:call->buf[i] offset:call->off[i] atIndex:(NSUInteger)i];
        }
        [enc setBuffer:st_b offset:0u atIndex:5];
        [enc setBytes:&lp length:sizeof lp atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((count + tw - 1u) / tw, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tw, 1u, 1u)];
        if (sum_b != nil) enc_summary(enc, c, st_b, sum_b, sum_off, 2u);
        [enc endEncoding];
        return BM_OK;
    }

    if (call->op == ASTRO_OP_OD) {
        const bm_astro_od_desc *d = (const bm_astro_od_desc *)call->desc;
        const NSUInteger tw = pso_width(c->od, ASTRO_OD_TG);
        if (tw == 0u || (st = check_pso_tg(c->od, tw)) != BM_OK) {
            return BM_ERR_UNSUPPORTED;
        }
        uint32_t types = d->flags == 0u ? (BM_ASTRO_OD_RANGE |
                                           BM_ASTRO_OD_RANGE_RATE |
                                           BM_ASTRO_OD_ANGLES)
                                        : d->flags;
        p_od op = {count,
                   d->n_obs,
                   d->n_stations,
                   d->max_iter,
                   types,
                   call->buf[4] != nil ? 1u : 0u,
                   call->buf[5] != nil ? 1u : 0u,
                   stats,
                   d->mu,
                   d->omega,
                   d->theta0,
                   d->sigma_range,
                   d->sigma_range_rate,
                   d->sigma_angle,
                   d->lambda0,
                   d->tol};
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        enc_init_state(enc, c, st_b);
        [enc setComputePipelineState:c->od];
        for (int i = 0; i < 6; i++) {
            id<MTLBuffer> b = call->buf[i] != nil ? call->buf[i] : dummy_w;
            [enc setBuffer:b
                    offset:(call->buf[i] != nil ? call->off[i] : 0u)
                   atIndex:(NSUInteger)i];
        }
        [enc setBuffer:st_b offset:0u atIndex:6];
        [enc setBytes:&op length:sizeof op atIndex:7];
        const uint64_t threads = (uint64_t)count * 32u;
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((threads + tw - 1u) /
                                                           tw),
                                              1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tw, 1u, 1u)];
        if (sum_b != nil) enc_summary(enc, c, st_b, sum_b, sum_off, 4u);
        [enc endEncoding];
        return BM_OK;
    }

    const bm_astro_conjunction_desc *d =
        (const bm_astro_conjunction_desc *)call->desc;
    if ((st = check_pso_tg(c->zero_u32, ASTRO_TG)) != BM_OK ||
        (st = check_pso_tg(c->conj_ephem, ASTRO_TG)) != BM_OK ||
        (st = check_pso_tg(c->conj_spheres, ASTRO_TG)) != BM_OK ||
        (st = check_pso_tg(c->conj_screen, ASTRO_TG)) != BM_OK ||
        (st = check_pso_tg(c->conj_finalize, ASTRO_TG)) != BM_OK) {
        return st;
    }
    const uint32_t n_obj = d->n_primary + d->n_catalog;
    const uint32_t K = d->n_intervals;
    const size_t eph_b = (size_t)n_obj * (K + 1u) * 6u * sizeof(float);
    const size_t sph_b = (size_t)n_obj * K * 4u * sizeof(float);
    const size_t aps_b = (size_t)n_obj * 2u * sizeof(float);
    if (!ensure_priv(sc, eng->dev, AS_SC_EPH, eph_b) ||
        !ensure_priv(sc, eng->dev, AS_SC_SPH, sph_b) ||
        !ensure_priv(sc, eng->dev, AS_SC_APS, aps_b)) {
        return BM_ERR_MEMORY;
    }
    p_conj cp = {d->n_primary,
                 d->n_catalog,
                 n_obj,
                 K,
                 d->max_events,
                 call->buf[2] != nil ? 1u : 0u,
                 call->buf[3] != nil ? 1u : 0u,
                 stats,
                 d->mu,
                 sqrtf(d->mu),
                 (float)((double)d->t_window / (double)K),
                 d->threshold,
                 d->hard_body_radius,
                 d->sigma,
                 0.0f,
                 0.0f};
    id<MTLBuffer> eph = sc->_priv[AS_SC_EPH];
    id<MTLBuffer> sph = sc->_priv[AS_SC_SPH];
    id<MTLBuffer> aps = sc->_priv[AS_SC_APS];
    id<MTLBuffer> psig = call->buf[2] != nil ? call->buf[2] : c->ro_dummy;
    id<MTLBuffer> csig = call->buf[3] != nil ? call->buf[3] : c->ro_dummy;
    const size_t psig_off = call->buf[2] != nil ? call->off[2] : 0u;
    const size_t csig_off = call->buf[3] != nil ? call->off[3] : 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_init_state(enc, c, st_b);

    uint32_t np = d->n_primary;
    [enc setComputePipelineState:c->zero_u32];
    [enc setBuffer:call->buf[4] offset:call->off[4] atIndex:0];
    [enc setBytes:&np length:sizeof np atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake((np + ASTRO_TG - 1u) / ASTRO_TG, 1u,
                                          1u)
        threadsPerThreadgroup:MTLSizeMake(ASTRO_TG, 1u, 1u)];

    const uint32_t n_eph = n_obj * (K + 1u);
    [enc setComputePipelineState:c->conj_ephem];
    [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0];
    [enc setBuffer:call->buf[1] offset:call->off[1] atIndex:1];
    [enc setBuffer:psig offset:psig_off atIndex:2];
    [enc setBuffer:csig offset:csig_off atIndex:3];
    [enc setBuffer:eph offset:0u atIndex:4];
    [enc setBuffer:aps offset:0u atIndex:5];
    [enc setBuffer:st_b offset:0u atIndex:6];
    [enc setBytes:&cp length:sizeof cp atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((n_eph + ASTRO_TG - 1u) / ASTRO_TG,
                                          1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(ASTRO_TG, 1u, 1u)];

    const uint32_t n_sph = n_obj * K;
    [enc setComputePipelineState:c->conj_spheres];
    [enc setBuffer:eph offset:0u atIndex:0];
    [enc setBuffer:sph offset:0u atIndex:1];
    [enc setBytes:&cp length:sizeof cp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((n_sph + ASTRO_TG - 1u) / ASTRO_TG,
                                          1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(ASTRO_TG, 1u, 1u)];

    [enc setComputePipelineState:c->conj_screen];
    [enc setBuffer:sph offset:0u atIndex:0];
    [enc setBuffer:aps offset:0u atIndex:1];
    [enc setBuffer:eph offset:0u atIndex:2];
    [enc setBuffer:psig offset:psig_off atIndex:3];
    [enc setBuffer:csig offset:csig_off atIndex:4];
    [enc setBuffer:call->buf[4] offset:call->off[4] atIndex:5];
    [enc setBuffer:call->buf[5] offset:call->off[5] atIndex:6];
    [enc setBuffer:call->buf[6] offset:call->off[6] atIndex:7];
    [enc setBuffer:st_b offset:0u atIndex:8];
    [enc setBytes:&cp length:sizeof cp atIndex:9];
    [enc setBuffer:c->gl64 offset:0u atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake((np + ASTRO_CONJ_PT - 1u) /
                                              ASTRO_CONJ_PT,
                                          (d->n_catalog + ASTRO_TG - 1u) /
                                              ASTRO_TG,
                                          1u)
        threadsPerThreadgroup:MTLSizeMake(ASTRO_TG, 1u, 1u)];

    [enc setComputePipelineState:c->conj_finalize];
    [enc setBuffer:call->buf[4] offset:call->off[4] atIndex:0];
    [enc setBuffer:call->buf[5] offset:call->off[5] atIndex:1];
    [enc setBuffer:call->buf[6] offset:call->off[6] atIndex:2];
    [enc setBuffer:st_b offset:0u atIndex:3];
    [enc setBytes:&cp length:sizeof cp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(np, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(ASTRO_TG, 1u, 1u)];

    if (sum_b != nil) enc_summary(enc, c, st_b, sum_b, sum_off, 3u);
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Argument validation shared by the encoders and the synchronous calls
// ---------------------------------------------------------------------------

static bm_status validate_call(astro_call *call, id<MTLBuffer> sum_b,
                               size_t sum_off)
{
    mtl_range outs[5];
    mtl_range ins[4];
    size_t n_out = 0u, n_in = 0u;
    switch (call->op) {
    case ASTRO_OP_KEPLER: {
        const bm_astro_kepler_desc *d = (const bm_astro_kepler_desc *)call->desc;
        const size_t n = d->n;
        if (!check_range4(call->buf[0], call->off[0], n * 24u) ||
            !check_range4(call->buf[1], call->off[1], n * 4u) ||
            !check_range4(call->buf[2], call->off[2], n * 24u) ||
            (call->buf[3] != nil &&
             !check_range4(call->buf[3], call->off[3], n * 144u))) {
            return BM_ERR_ARG;
        }
        outs[n_out++] = (mtl_range){call->buf[2], call->off[2], n * 24u};
        outs[n_out++] = (mtl_range){call->buf[3], call->off[3],
                                    call->buf[3] != nil ? n * 144u : 0u};
        ins[n_in++] = (mtl_range){call->buf[0], call->off[0], n * 24u};
        ins[n_in++] = (mtl_range){call->buf[1], call->off[1], n * 4u};
        call->n = d->n;
        break;
    }
    case ASTRO_OP_PROP: {
        const bm_astro_propagate_desc *d =
            (const bm_astro_propagate_desc *)call->desc;
        const size_t n = d->n;
        const int drag = d->rho0 > 0.0f;
        if (!check_range4(call->buf[0], call->off[0], n * 24u) ||
            !check_range4(call->buf[2], call->off[2], n * 24u) ||
            (drag && !check_range4(call->buf[1], call->off[1], n * 4u))) {
            return BM_ERR_ARG;
        }
        if (!drag) call->buf[1] = nil;
        outs[n_out++] = (mtl_range){call->buf[2], call->off[2], n * 24u};
        ins[n_in++] = (mtl_range){call->buf[0], call->off[0], n * 24u};
        ins[n_in++] = (mtl_range){call->buf[1], call->off[1],
                                  drag ? n * 4u : 0u};
        call->n = d->n;
        break;
    }
    case ASTRO_OP_LAMBERT: {
        const bm_astro_lambert_desc *d =
            (const bm_astro_lambert_desc *)call->desc;
        const size_t n = d->n;
        if (!check_range4(call->buf[0], call->off[0], n * 12u) ||
            !check_range4(call->buf[1], call->off[1], n * 12u) ||
            !check_range4(call->buf[2], call->off[2], n * 4u) ||
            !check_range4(call->buf[3], call->off[3], n * 12u) ||
            !check_range4(call->buf[4], call->off[4], n * 12u)) {
            return BM_ERR_ARG;
        }
        outs[n_out++] = (mtl_range){call->buf[3], call->off[3], n * 12u};
        outs[n_out++] = (mtl_range){call->buf[4], call->off[4], n * 12u};
        ins[n_in++] = (mtl_range){call->buf[0], call->off[0], n * 12u};
        ins[n_in++] = (mtl_range){call->buf[1], call->off[1], n * 12u};
        ins[n_in++] = (mtl_range){call->buf[2], call->off[2], n * 4u};
        call->n = d->n;
        break;
    }
    case ASTRO_OP_CONJ: {
        const bm_astro_conjunction_desc *d =
            (const bm_astro_conjunction_desc *)call->desc;
        const size_t np = d->n_primary, nc = d->n_catalog;
        const size_t slots = np * d->max_events;
        if (!check_range4(call->buf[0], call->off[0], np * 24u) ||
            !check_range4(call->buf[1], call->off[1], nc * 24u) ||
            (call->buf[2] != nil &&
             !check_range4(call->buf[2], call->off[2], np * 4u)) ||
            (call->buf[3] != nil &&
             !check_range4(call->buf[3], call->off[3], nc * 4u)) ||
            !check_range4(call->buf[4], call->off[4], np * 4u) ||
            !check_range4(call->buf[5], call->off[5], slots * 4u) ||
            !check_range4(call->buf[6], call->off[6], slots * 16u)) {
            return BM_ERR_ARG;
        }
        outs[n_out++] = (mtl_range){call->buf[4], call->off[4], np * 4u};
        outs[n_out++] = (mtl_range){call->buf[5], call->off[5], slots * 4u};
        outs[n_out++] = (mtl_range){call->buf[6], call->off[6], slots * 16u};
        ins[n_in++] = (mtl_range){call->buf[0], call->off[0], np * 24u};
        ins[n_in++] = (mtl_range){call->buf[1], call->off[1], nc * 24u};
        ins[n_in++] = (mtl_range){call->buf[2], call->off[2],
                                  call->buf[2] != nil ? np * 4u : 0u};
        ins[n_in++] = (mtl_range){call->buf[3], call->off[3],
                                  call->buf[3] != nil ? nc * 4u : 0u};
        call->n = d->n_primary;
        break;
    }
    default: {
        const bm_astro_od_desc *d = (const bm_astro_od_desc *)call->desc;
        const size_t nb = d->n_batch;
        if (!check_range4(call->buf[0], call->off[0], nb * 24u) ||
            !check_range4(call->buf[1], call->off[1],
                          nb * (size_t)d->n_obs * 24u) ||
            !check_range4(call->buf[2], call->off[2],
                          (size_t)d->n_stations * 12u) ||
            !check_range4(call->buf[3], call->off[3], nb * 24u) ||
            (call->buf[4] != nil &&
             !check_range4(call->buf[4], call->off[4], nb * 144u)) ||
            (call->buf[5] != nil &&
             !check_range4(call->buf[5], call->off[5], nb * 16u))) {
            return BM_ERR_ARG;
        }
        outs[n_out++] = (mtl_range){call->buf[3], call->off[3], nb * 24u};
        outs[n_out++] = (mtl_range){call->buf[4], call->off[4],
                                    call->buf[4] != nil ? nb * 144u : 0u};
        outs[n_out++] = (mtl_range){call->buf[5], call->off[5],
                                    call->buf[5] != nil ? nb * 16u : 0u};
        ins[n_in++] = (mtl_range){call->buf[0], call->off[0], nb * 24u};
        ins[n_in++] = (mtl_range){call->buf[1], call->off[1],
                                  nb * (size_t)d->n_obs * 24u};
        ins[n_in++] = (mtl_range){call->buf[2], call->off[2],
                                  (size_t)d->n_stations * 12u};
        call->n = d->n_batch;
        break;
    }
    }
    if (sum_b != nil) {
        const size_t sb = BM_ASTRO_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(sum_b, sum_off, sb)) return BM_ERR_ARG;
        outs[n_out++] = (mtl_range){sum_b, sum_off, sb};
    }
    return check_mtl_overlaps(outs, n_out, ins, n_in) ? BM_ERR_ARG : BM_OK;
}

static int call_any_private(const astro_call *call)
{
    for (int i = 0; i < 8; i++) {
        if (is_private_buf(call->buf[i])) return 1;
    }
    return 0;
}

static inline float *fptr(const astro_call *c, int i)
{
    if (c->buf[i] == nil) return NULL;
    return (float *)((char *)c->buf[i].contents + c->off[i]);
}

static bm_status cpu_range_op(const astro_call *c, uint32_t start,
                              uint32_t end, uint32_t threads, double *s)
{
    switch (c->op) {
    case ASTRO_OP_KEPLER:
        return bm_cpu_astro_kepler_range_f32(
            (const bm_astro_kepler_desc *)c->desc, fptr(c, 0), fptr(c, 1),
            fptr(c, 2), fptr(c, 3), start, end, threads, s);
    case ASTRO_OP_PROP:
        return bm_cpu_astro_propagate_range_f32(
            (const bm_astro_propagate_desc *)c->desc, fptr(c, 0), fptr(c, 1),
            fptr(c, 2), start, end, threads, s);
    case ASTRO_OP_LAMBERT:
        return bm_cpu_astro_lambert_range_f32(
            (const bm_astro_lambert_desc *)c->desc, fptr(c, 0), fptr(c, 1),
            fptr(c, 2), fptr(c, 3), fptr(c, 4), start, end, threads, s);
    default:
        return bm_cpu_astro_batch_od_range_f32(
            (const bm_astro_od_desc *)c->desc, fptr(c, 0), fptr(c, 1),
            fptr(c, 2), fptr(c, 3), fptr(c, 4), fptr(c, 5), start, end,
            threads, s);
    }
}

static bm_status cpu_full_op(const astro_call *c,
                             const bm_astro_params *params, void *info)
{
    switch (c->op) {
    case ASTRO_OP_KEPLER:
        return bm_cpu_astro_kepler_f32((const bm_astro_kepler_desc *)c->desc,
                                       fptr(c, 0), fptr(c, 1), fptr(c, 2),
                                       fptr(c, 3), params,
                                       (bm_astro_kepler_info *)info);
    case ASTRO_OP_PROP:
        return bm_cpu_astro_propagate_f32(
            (const bm_astro_propagate_desc *)c->desc, fptr(c, 0), fptr(c, 1),
            fptr(c, 2), params, (bm_astro_propagate_info *)info);
    case ASTRO_OP_LAMBERT:
        return bm_cpu_astro_lambert_f32((const bm_astro_lambert_desc *)c->desc,
                                        fptr(c, 0), fptr(c, 1), fptr(c, 2),
                                        fptr(c, 3), fptr(c, 4), params,
                                        (bm_astro_lambert_info *)info);
    case ASTRO_OP_CONJ:
        return bm_cpu_astro_conjunction_f32(
            (const bm_astro_conjunction_desc *)c->desc, fptr(c, 0), fptr(c, 1),
            fptr(c, 2), fptr(c, 3), (uint32_t *)fptr(c, 4),
            (uint32_t *)fptr(c, 5), fptr(c, 6), params,
            (bm_astro_conjunction_info *)info);
    default:
        return bm_cpu_astro_batch_od_f32((const bm_astro_od_desc *)c->desc,
                                         fptr(c, 0), fptr(c, 1), fptr(c, 2),
                                         fptr(c, 3), fptr(c, 4), fptr(c, 5),
                                         params, (bm_astro_od_info *)info);
    }
}

static bm_status conj_info_from_state(const gpu_astro_state *s, double gpu_ns,
                                      bm_astro_conjunction_info *info)
{
    if (info == NULL) return BM_OK;
    const double mn = (double)state_f32(s->mn[0]);
    const double pc = (double)state_f32(s->mx[0]);
    if (isnan(mn) || !isfinite(pc)) return BM_ERR_NONFINITE;
    info->events = (uint64_t)s->cnt_lo | ((uint64_t)s->cnt_hi << 32);
    info->overflow = s->cnt2;
    info->pad0 = 0u;
    info->min_miss = mn;
    info->max_pc = pc;
    info->gpu_ns = gpu_ns;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Synchronous driver: CPU, GPU, or a 128-byte-disjoint unified-memory split
// ---------------------------------------------------------------------------

static bm_status run_gpu_locked(bm_gpu_astro *ctx, const astro_call *call,
                                int force_ts, void *info, double *gpu_ns,
                                gpu_astro_state *state_out, uint64_t *t_done)
{
    BmAstroScratch *sc = ctx->sync_scratch;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) return BM_ERR_METAL;
    bm_status st = encode_op(ctx, cb, sc, call, call->n, info != NULL, nil, 0u);
    if (st != BM_OK) return st;
    *gpu_ns = 0.0;
    bm_status gst =
        commit_and_wait_locked(ctx, cb, force_ts,
                               (force_ts || info != NULL) ? gpu_ns : NULL,
                               t_done);
    if (gst != BM_OK) return gst;
    memcpy(state_out, sc->_state.contents, sizeof *state_out);
    return err_to_status(state_out->err);
}

static bm_status run_sync(bm_gpu_astro *ctx, astro_call *call,
                          const bm_astro_params *params, void *info)
{
    bm_status st = validate_call(call, nil, 0u);
    if (st != BM_OK) return st;
    const int any_priv = call_any_private(call);
    if ((ctx->mode == BM_ASTRO_CPU || ctx->mode == BM_ASTRO_HETERO) &&
        any_priv) {
        return BM_ERR_ARG;
    }
    const double item_work = call_item_work(call);
    const double work = item_work * (double)call->n;
    bm_astro_mode eff = ctx->mode;
    if (eff == BM_ASTRO_AUTO) {
        eff = (!any_priv && work < call_auto_min_work(call)) ? BM_ASTRO_CPU
                                                             : BM_ASTRO_GPU;
    }
    if (eff == BM_ASTRO_CPU) {
        if (ctx->mode == BM_ASTRO_AUTO &&
            work >= (double)ASTRO_AUTO_ONE_THREAD_WORK) {
            const bm_astro_params one = {1u, params ? params->flags : 0u};
            return cpu_full_op(call, &one, info);
        }
        return cpu_full_op(call, params, info);
    }
    const uint32_t threads = params ? params->threads : 0u;
    const int op = call->op;

    pthread_mutex_lock(&ctx->lock);
    if (eff == BM_ASTRO_HETERO && op != ASTRO_OP_CONJ) {
        const uint64_t key = call_shape_key(call);
        const double frac = hetero_choose_frac(ctx, op, key, work, 0.9);
        const int cal_wait = want_hetero_cal_wait(ctx, op, key);
        if (frac <= 0.0) {
            pthread_mutex_unlock(&ctx->lock);
            const uint64_t t_0 = bm_cpu_now_ns();
            bm_status cst = cpu_full_op(call, params, info);
            const uint64_t t_1 = bm_cpu_now_ns();
            pthread_mutex_lock(&ctx->lock);
            hetero_record(ctx, op, key, 0.0, 0.0, 0ull, 0ull, 0ull, 0,
                          ASTRO_PATH_CPU, info == NULL ? t_1 - t_0 : 0ull);
            pthread_mutex_unlock(&ctx->lock);
            return cst;
        }
        const uint32_t g =
            frac >= 1.0 ? call->n
                        : choose_hetero_gpu_items(call->n, frac,
                                                  call_split_step(call));
        if (g > 0u && g < call->n) {
            const uint64_t t_0 = bm_cpu_now_ns();
            BmAstroScratch *sc = ctx->sync_scratch;
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = encode_op(ctx, cb, sc, call, g, info != NULL, nil, 0u);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const int want_ts = cal_wait || info != NULL;
            const uint64_t sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];

            double cs[4] = {0.0, 0.0, 0.0, 0.0};
            const uint64_t t_c0 = bm_cpu_now_ns();
            bm_status cst = cpu_range_op(call, g, call->n, threads, cs);
            const uint64_t t_c1 = bm_cpu_now_ns();

            double gpu_ns = 0.0;
            bm_status gst = wait_event_spin(ctx, sig);
            const uint64_t t_g1 = bm_cpu_now_ns();
            if (gst == BM_OK && want_ts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    gst = BM_ERR_GPU;
                } else {
                    CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                    gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                }
            } else if (gst == BM_OK &&
                       cb.status == MTLCommandBufferStatusError) {
                gst = BM_ERR_GPU;
            }
            if (gst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return gst;
            }
            gpu_astro_state gs_state;
            memcpy(&gs_state, sc->_state.contents, sizeof gs_state);
            bm_status fst = merge_status(err_to_status(gs_state.err), cst);
            if (info != NULL && info_on_status(op, fst)) {
                double gs[4];
                state_to_stats(op, &gs_state, gs);
                merge_stats(op, gs, cs);
                bm_status ist = fill_info(op, gs, gpu_ns, info);
                if (ist != BM_OK) fst = ist;
            }
            const uint64_t gns_u = (uint64_t)gpu_ns;
            const uint64_t cns_u = t_c1 - t_c0;
            const uint64_t lns =
                want_ts ? measure_gpu_launch_ns(cb, t_g1 - t_c0, gns_u, cns_u)
                        : 0ull;
            hetero_record(ctx, op, key, (double)g * item_work,
                          (double)(call->n - g) * item_work, gns_u, cns_u, lns,
                          want_ts, ASTRO_PATH_SPLIT,
                          info == NULL ? t_g1 - t_0 : 0ull);
            pthread_mutex_unlock(&ctx->lock);
            return fst;
        }
        double gpu_ns = 0.0;
        gpu_astro_state s;
        uint64_t t_spin = 0ull;
        const uint64_t t_0 = bm_cpu_now_ns();
        bm_status gst =
            run_gpu_locked(ctx, call, cal_wait, info, &gpu_ns, &s, &t_spin);
        if (gst == BM_OK || gst == BM_ERR_NONFINITE || gst == BM_ERR_RANGE) {
            const int waited = cal_wait || info != NULL;
            hetero_record(ctx, op, key, work, 0.0, (uint64_t)gpu_ns, 0ull,
                          0ull, waited, ASTRO_PATH_GPU,
                          (info == NULL && t_spin > t_0) ? t_spin - t_0 : 0ull);
        }
        if (info != NULL && info_on_status(op, gst)) {
            double gs[4];
            state_to_stats(op, &s, gs);
            bm_status ist = fill_info(op, gs, gpu_ns, info);
            if (ist != BM_OK) gst = ist;
        }
        pthread_mutex_unlock(&ctx->lock);
        return gst;
    }

    double gpu_ns = 0.0;
    gpu_astro_state s;
    bm_status gst = run_gpu_locked(ctx, call, 0, info, &gpu_ns, &s, NULL);
    if (op == ASTRO_OP_CONJ) {
        if (info != NULL && (gst == BM_OK || gst == BM_ERR_RANGE)) {
            bm_status ist = conj_info_from_state(
                &s, gpu_ns, (bm_astro_conjunction_info *)info);
            if (ist != BM_OK) gst = ist;
        }
    } else if (info != NULL && info_on_status(op, gst)) {
        double gs[4];
        state_to_stats(op, &s, gs);
        bm_status ist = fill_info(op, gs, gpu_ns, info);
        if (ist != BM_OK) gst = ist;
    }
    pthread_mutex_unlock(&ctx->lock);
    return gst;
}

static bm_status run_encode(bm_gpu_astro *ctx, void *cb_ptr, astro_call *call,
                            void *summary_buf, size_t summary_off)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;
    bm_status st = validate_call(call, sb, summary_off);
    if (st != BM_OK) return st;
    BmAstroScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = encode_op(ctx, cb, sc, call, call->n, sb != nil, sb, summary_off);
    finish_encode_scratch(ctx, cb, sc, st);
    return st;
}

// ---------------------------------------------------------------------------
// Public composable _encode APIs
// ---------------------------------------------------------------------------

#define ASTRO_BUF(p) ((__bridge id<MTLBuffer>)(p))

bm_status bm_gpu_astro_kepler_f32_encode(
    bm_gpu_astro *ctx, void *cb, const bm_astro_kepler_desc *desc,
    void *state_in_buf, size_t state_in_off, void *dt_buf, size_t dt_off,
    void *state_out_buf, size_t state_out_off, void *stm_out_buf,
    size_t stm_out_off, void *summary_buf, size_t summary_off,
    const bm_astro_params *params)
{
    bm_status st = bm_astro_kepler_desc_check(desc);
    if (st != BM_OK) return st;
    if ((st = bm_astro_params_check(params)) != BM_OK) return st;
    @autoreleasepool {
        astro_call call;
        memset(&call, 0, sizeof call);
        call.op = ASTRO_OP_KEPLER;
        call.desc = desc;
        call.buf[0] = ASTRO_BUF(state_in_buf);
        call.off[0] = state_in_off;
        call.buf[1] = ASTRO_BUF(dt_buf);
        call.off[1] = dt_off;
        call.buf[2] = ASTRO_BUF(state_out_buf);
        call.off[2] = state_out_off;
        call.buf[3] = ASTRO_BUF(stm_out_buf);
        call.off[3] = stm_out_off;
        return run_encode(ctx, cb, &call, summary_buf, summary_off);
    }
}

bm_status bm_gpu_astro_propagate_f32_encode(
    bm_gpu_astro *ctx, void *cb, const bm_astro_propagate_desc *desc,
    void *state_in_buf, size_t state_in_off, void *bc_buf, size_t bc_off,
    void *state_out_buf, size_t state_out_off, void *summary_buf,
    size_t summary_off, const bm_astro_params *params)
{
    bm_status st = bm_astro_propagate_desc_check(desc);
    if (st != BM_OK) return st;
    if ((st = bm_astro_params_check(params)) != BM_OK) return st;
    @autoreleasepool {
        astro_call call;
        memset(&call, 0, sizeof call);
        call.op = ASTRO_OP_PROP;
        call.desc = desc;
        call.buf[0] = ASTRO_BUF(state_in_buf);
        call.off[0] = state_in_off;
        call.buf[1] = ASTRO_BUF(bc_buf);
        call.off[1] = bc_off;
        call.buf[2] = ASTRO_BUF(state_out_buf);
        call.off[2] = state_out_off;
        return run_encode(ctx, cb, &call, summary_buf, summary_off);
    }
}

bm_status bm_gpu_astro_lambert_f32_encode(
    bm_gpu_astro *ctx, void *cb, const bm_astro_lambert_desc *desc,
    void *r1_buf, size_t r1_off, void *r2_buf, size_t r2_off, void *tof_buf,
    size_t tof_off, void *v1_out_buf, size_t v1_out_off, void *v2_out_buf,
    size_t v2_out_off, void *summary_buf, size_t summary_off,
    const bm_astro_params *params)
{
    bm_status st = bm_astro_lambert_desc_check(desc);
    if (st != BM_OK) return st;
    if ((st = bm_astro_params_check(params)) != BM_OK) return st;
    @autoreleasepool {
        astro_call call;
        memset(&call, 0, sizeof call);
        call.op = ASTRO_OP_LAMBERT;
        call.desc = desc;
        call.buf[0] = ASTRO_BUF(r1_buf);
        call.off[0] = r1_off;
        call.buf[1] = ASTRO_BUF(r2_buf);
        call.off[1] = r2_off;
        call.buf[2] = ASTRO_BUF(tof_buf);
        call.off[2] = tof_off;
        call.buf[3] = ASTRO_BUF(v1_out_buf);
        call.off[3] = v1_out_off;
        call.buf[4] = ASTRO_BUF(v2_out_buf);
        call.off[4] = v2_out_off;
        return run_encode(ctx, cb, &call, summary_buf, summary_off);
    }
}

bm_status bm_gpu_astro_conjunction_f32_encode(
    bm_gpu_astro *ctx, void *cb, const bm_astro_conjunction_desc *desc,
    void *primary_buf, size_t primary_off, void *catalog_buf,
    size_t catalog_off, void *primary_sigma_buf, size_t primary_sigma_off,
    void *catalog_sigma_buf, size_t catalog_sigma_off, void *event_count_buf,
    size_t event_count_off, void *event_index_buf, size_t event_index_off,
    void *event_data_buf, size_t event_data_off, void *summary_buf,
    size_t summary_off, const bm_astro_params *params)
{
    bm_status st = bm_astro_conjunction_desc_check(desc);
    if (st != BM_OK) return st;
    if ((st = bm_astro_params_check(params)) != BM_OK) return st;
    @autoreleasepool {
        astro_call call;
        memset(&call, 0, sizeof call);
        call.op = ASTRO_OP_CONJ;
        call.desc = desc;
        call.buf[0] = ASTRO_BUF(primary_buf);
        call.off[0] = primary_off;
        call.buf[1] = ASTRO_BUF(catalog_buf);
        call.off[1] = catalog_off;
        call.buf[2] = ASTRO_BUF(primary_sigma_buf);
        call.off[2] = primary_sigma_off;
        call.buf[3] = ASTRO_BUF(catalog_sigma_buf);
        call.off[3] = catalog_sigma_off;
        call.buf[4] = ASTRO_BUF(event_count_buf);
        call.off[4] = event_count_off;
        call.buf[5] = ASTRO_BUF(event_index_buf);
        call.off[5] = event_index_off;
        call.buf[6] = ASTRO_BUF(event_data_buf);
        call.off[6] = event_data_off;
        return run_encode(ctx, cb, &call, summary_buf, summary_off);
    }
}

bm_status bm_gpu_astro_batch_od_f32_encode(
    bm_gpu_astro *ctx, void *cb, const bm_astro_od_desc *desc,
    void *x0_guess_buf, size_t x0_guess_off, void *obs_buf, size_t obs_off,
    void *stations_buf, size_t stations_off, void *x0_out_buf,
    size_t x0_out_off, void *cov_out_buf, size_t cov_out_off,
    void *stats_out_buf, size_t stats_out_off, void *summary_buf,
    size_t summary_off, const bm_astro_params *params)
{
    bm_status st = bm_astro_od_desc_check(desc);
    if (st != BM_OK) return st;
    if ((st = bm_astro_params_check(params)) != BM_OK) return st;
    @autoreleasepool {
        astro_call call;
        memset(&call, 0, sizeof call);
        call.op = ASTRO_OP_OD;
        call.desc = desc;
        call.buf[0] = ASTRO_BUF(x0_guess_buf);
        call.off[0] = x0_guess_off;
        call.buf[1] = ASTRO_BUF(obs_buf);
        call.off[1] = obs_off;
        call.buf[2] = ASTRO_BUF(stations_buf);
        call.off[2] = stations_off;
        call.buf[3] = ASTRO_BUF(x0_out_buf);
        call.off[3] = x0_out_off;
        call.buf[4] = ASTRO_BUF(cov_out_buf);
        call.off[4] = cov_out_off;
        call.buf[5] = ASTRO_BUF(stats_out_buf);
        call.off[5] = stats_out_off;
        return run_encode(ctx, cb, &call, summary_buf, summary_off);
    }
}

// ---------------------------------------------------------------------------
// Public synchronous APIs
// ---------------------------------------------------------------------------

bm_status bm_gpu_astro_kepler_f32(bm_gpu_astro *ctx,
                                  const bm_astro_kepler_desc *desc,
                                  void *state_in_buf, void *dt_buf,
                                  void *state_out_buf, void *stm_out_buf,
                                  const bm_astro_params *params,
                                  bm_astro_kepler_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_astro_kepler_desc_check(desc);
    if (st != BM_OK) return st;
    if ((st = bm_astro_params_check(params)) != BM_OK) return st;
    @autoreleasepool {
        astro_call call;
        memset(&call, 0, sizeof call);
        call.op = ASTRO_OP_KEPLER;
        call.desc = desc;
        call.buf[0] = ASTRO_BUF(state_in_buf);
        call.buf[1] = ASTRO_BUF(dt_buf);
        call.buf[2] = ASTRO_BUF(state_out_buf);
        call.buf[3] = ASTRO_BUF(stm_out_buf);
        return run_sync(ctx, &call, params, info);
    }
}

bm_status bm_gpu_astro_propagate_f32(bm_gpu_astro *ctx,
                                     const bm_astro_propagate_desc *desc,
                                     void *state_in_buf, void *bc_buf,
                                     void *state_out_buf,
                                     const bm_astro_params *params,
                                     bm_astro_propagate_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_astro_propagate_desc_check(desc);
    if (st != BM_OK) return st;
    if ((st = bm_astro_params_check(params)) != BM_OK) return st;
    @autoreleasepool {
        astro_call call;
        memset(&call, 0, sizeof call);
        call.op = ASTRO_OP_PROP;
        call.desc = desc;
        call.buf[0] = ASTRO_BUF(state_in_buf);
        call.buf[1] = ASTRO_BUF(bc_buf);
        call.buf[2] = ASTRO_BUF(state_out_buf);
        return run_sync(ctx, &call, params, info);
    }
}

bm_status bm_gpu_astro_lambert_f32(bm_gpu_astro *ctx,
                                   const bm_astro_lambert_desc *desc,
                                   void *r1_buf, void *r2_buf, void *tof_buf,
                                   void *v1_out_buf, void *v2_out_buf,
                                   const bm_astro_params *params,
                                   bm_astro_lambert_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_astro_lambert_desc_check(desc);
    if (st != BM_OK) return st;
    if ((st = bm_astro_params_check(params)) != BM_OK) return st;
    @autoreleasepool {
        astro_call call;
        memset(&call, 0, sizeof call);
        call.op = ASTRO_OP_LAMBERT;
        call.desc = desc;
        call.buf[0] = ASTRO_BUF(r1_buf);
        call.buf[1] = ASTRO_BUF(r2_buf);
        call.buf[2] = ASTRO_BUF(tof_buf);
        call.buf[3] = ASTRO_BUF(v1_out_buf);
        call.buf[4] = ASTRO_BUF(v2_out_buf);
        return run_sync(ctx, &call, params, info);
    }
}

bm_status bm_gpu_astro_conjunction_f32(
    bm_gpu_astro *ctx, const bm_astro_conjunction_desc *desc,
    void *primary_buf, void *catalog_buf, void *primary_sigma_buf,
    void *catalog_sigma_buf, void *event_count_buf, void *event_index_buf,
    void *event_data_buf, const bm_astro_params *params,
    bm_astro_conjunction_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_astro_conjunction_desc_check(desc);
    if (st != BM_OK) return st;
    if ((st = bm_astro_params_check(params)) != BM_OK) return st;
    @autoreleasepool {
        astro_call call;
        memset(&call, 0, sizeof call);
        call.op = ASTRO_OP_CONJ;
        call.desc = desc;
        call.buf[0] = ASTRO_BUF(primary_buf);
        call.buf[1] = ASTRO_BUF(catalog_buf);
        call.buf[2] = ASTRO_BUF(primary_sigma_buf);
        call.buf[3] = ASTRO_BUF(catalog_sigma_buf);
        call.buf[4] = ASTRO_BUF(event_count_buf);
        call.buf[5] = ASTRO_BUF(event_index_buf);
        call.buf[6] = ASTRO_BUF(event_data_buf);
        return run_sync(ctx, &call, params, info);
    }
}

bm_status bm_gpu_astro_batch_od_f32(bm_gpu_astro *ctx,
                                    const bm_astro_od_desc *desc,
                                    void *x0_guess_buf, void *obs_buf,
                                    void *stations_buf, void *x0_out_buf,
                                    void *cov_out_buf, void *stats_out_buf,
                                    const bm_astro_params *params,
                                    bm_astro_od_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_astro_od_desc_check(desc);
    if (st != BM_OK) return st;
    if ((st = bm_astro_params_check(params)) != BM_OK) return st;
    @autoreleasepool {
        astro_call call;
        memset(&call, 0, sizeof call);
        call.op = ASTRO_OP_OD;
        call.desc = desc;
        call.buf[0] = ASTRO_BUF(x0_guess_buf);
        call.buf[1] = ASTRO_BUF(obs_buf);
        call.buf[2] = ASTRO_BUF(stations_buf);
        call.buf[3] = ASTRO_BUF(x0_out_buf);
        call.buf[4] = ASTRO_BUF(cov_out_buf);
        call.buf[5] = ASTRO_BUF(stats_out_buf);
        return run_sync(ctx, &call, params, info);
    }
}
