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

#include <baremetal/mhd.h>
#include <baremetal/timing.h>

#define MHD_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define MHD_HETERO_CAL_CALLS 4u
#define MHD_HETERO_RATE_WEIGHT 0.5
#define MHD_HETERO_SNAP_RATIO 1.15
#define MHD_HETERO_OH_CAP_NS 80000ull
#define MHD_HETERO_HYSTERESIS 0.02
#define MHD_HETERO_MIN_FRAC 0.08
#define MHD_HETERO_MAX_FRAC 0.96
#define MHD_HETERO_INIT_FRAC 0.85
#define MHD_HETERO_CPU_CHECK_NS 2000000ull
#define MHD_HETERO_IDLE_NS 20000000ull
#define MHD_HETERO_GPU_PROBE_CALLS 3u
#define MHD_HETERO_SPLIT_GAIN 1.10
#define MHD_AUTO_GPU_MIN_WORK 4096ull
#define MHD_TG_MAX 256u
#define MHD_TG_MIN 32u

// CPU range workers from src/cpu_mhd.c, shared with this file only.
__attribute__((visibility("hidden"))) bm_status
bm_cpu_mhd_riemann_range(const float *ul, const float *ur, float *flux,
                         const bm_mhd_riemann_params *params, uint32_t lo,
                         uint32_t hi, float *smax_out);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_mhd_reconstruct_range(const float *q, float *ql, float *qr,
                             const bm_mhd_reconstruct_params *params,
                             uint64_t lo, uint64_t hi);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_mhd_steps_range(const float *u_in, const float *b_in, float *u_out,
                       float *b_out, const bm_mhd_step_params *params,
                       int mhd, uint32_t g_lo, uint32_t g_hi, int want_div,
                       double *t_out, double *dt_out, double *div_out);

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_mhd_mode m)
{
    return m >= BM_MHD_AUTO && m <= BM_MHD_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range(id<MTLBuffer> buf, size_t off, size_t need,
                              size_t align)
{
    if (buf == nil || (off % align) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    return 1;
}

static inline int bufs_overlap(id<MTLBuffer> a, size_t a_off, size_t a_len,
                               id<MTLBuffer> b, size_t b_off, size_t b_len)
{
    if (a == nil || b == nil || a != b || a_len == 0u || b_len == 0u) return 0;
    return a_off < b_off + b_len && b_off < a_off + a_len;
}

static bm_status check_m_x_n_overlaps(id<MTLBuffer> __strong *outs,
                                      const size_t *o_offs,
                                      const size_t *o_lens, int n_outs,
                                      id<MTLBuffer> __strong *ins,
                                      const size_t *i_offs,
                                      const size_t *i_lens, int n_ins)
{
    for (int i = 0; i < n_outs; i++) {
        if (outs[i] == nil || o_lens[i] == 0u) continue;
        for (int j = i + 1; j < n_outs; j++) {
            if (outs[j] == nil || o_lens[j] == 0u) continue;
            if (bufs_overlap(outs[i], o_offs[i], o_lens[i], outs[j], o_offs[j],
                             o_lens[j])) {
                return BM_ERR_ARG;
            }
        }
        for (int k = 0; k < n_ins; k++) {
            if (ins[k] == nil || i_lens[k] == 0u) continue;
            if (bufs_overlap(outs[i], o_offs[i], o_lens[i], ins[k], i_offs[k],
                             i_lens[k])) {
                return BM_ERR_ARG;
            }
        }
    }
    return BM_OK;
}

static inline int check_tg_fit(id<MTLComputePipelineState> pso, uint32_t tg)
{
    return pso != nil && (uint32_t)pso.maxTotalThreadsPerThreadgroup >= tg;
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

static uint64_t cacheline_step_u64(uint64_t stride_bytes)
{
    uint64_t g = gcd_u64(stride_bytes & 127ull, 128ull);
    return g > 0ull ? (128ull / g) : 128ull;
}

static inline uint64_t mix64(uint64_t h, uint64_t v)
{
    h ^= v * 0x9E3779B97F4A7C15ull;
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
    return h ^ (h >> 31);
}

static inline uint64_t shape_key_mhd(const uint64_t *vals, int count)
{
    uint64_t h = 0x4D48443353484B31ull;
    for (int i = 0; i < count; i++) h = mix64(h, vals[i]);
    return h == 0ull ? 1ull : h;
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline uint64_t f64_to_u64_nearest(double v)
{
    if (!isfinite(v) || v <= 0.0) return 0ull;
    return (uint64_t)(v + 0.5);
}

// ---------------------------------------------------------------------------
// Host / MSL layout-matched parameter blocks
// ---------------------------------------------------------------------------

typedef struct gpu_mhd_rp {
    uint32_t n;
    uint32_t solver;
    uint32_t ws;
    float gamma;
} gpu_mhd_rp;

typedef struct gpu_mhd_cp {
    uint32_t nx, ny, nz, nv;
    uint32_t axis, method, bc, mask;
    uint32_t count, pad0, pad1, pad2;
} gpu_mhd_cp;

typedef struct gpu_mhd_sp {
    uint32_t nx, ny, nz, nb;
    uint32_t ncell, nface, foff1, foff2;
    uint32_t nf0, nf1, nf2, mhd;
    uint32_t ne0, ne1, ne2, recon;
    int32_t bcx, bcy, bcz, ws;
    float dx, dy, dz, gamma;
    float idx, idy, idz, h;
    float cfl, dt_fixed, a0, a1;
    uint32_t first, check_out, want_speed, stage;
    uint32_t is_init, pad0, pad1, pad2;
} gpu_mhd_sp;

_Static_assert(sizeof(gpu_mhd_rp) == 16u, "riemann block layout");
_Static_assert(sizeof(gpu_mhd_cp) == 48u, "reconstruct block layout");
_Static_assert(sizeof(gpu_mhd_sp) == 160u, "stepper block layout");

// ---------------------------------------------------------------------------
// Metal Shading Language source
// ---------------------------------------------------------------------------

static NSString *mhd_metal_source(void)
{
    return @
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "#define MHD_ERR_NF 1u\n"
        "#define MHD_ERR_RANGE 2u\n"
        "#define MHD_FLT_MIN 1.17549435e-38f\n"
        "#define MHD_WENO_EPS 1.0e-30f\n"
        "#define MHD_DEGEN_REL 1.0e-6f\n"
        "#define MHD_DIV_TINY 1.0e-30f\n"
        "\n"
        "struct mhd_rp {\n"
        "    uint n;\n"
        "    uint solver;\n"
        "    uint ws;\n"
        "    float gamma;\n"
        "};\n"
        "\n"
        "struct mhd_cp {\n"
        "    uint nx, ny, nz, nv;\n"
        "    uint axis, method, bc, mask;\n"
        "    uint count, pad0, pad1, pad2;\n"
        "};\n"
        "\n"
        "struct mhd_sp {\n"
        "    uint nx, ny, nz, nb;\n"
        "    uint ncell, nface, foff1, foff2;\n"
        "    uint nf0, nf1, nf2, mhd;\n"
        "    uint ne0, ne1, ne2, recon;\n"
        "    int bcx, bcy, bcz, ws;\n"
        "    float dx, dy, dz, gamma;\n"
        "    float idx, idy, idz, h;\n"
        "    float cfl, dt_fixed, a0, a1;\n"
        "    uint first, check_out, want_speed, stage;\n"
        "    uint is_init, pad0, pad1, pad2;\n"
        "};\n"
        "\n"
        "struct prim {\n"
        "    float r, vn, vt1, vt2, p, bn, bt1, bt2;\n"
        "};\n"
        "\n"
        "struct flx {\n"
        "    float fr, fmn, fmt1, fmt2, fe, fbt1, fbt2;\n"
        "};\n"
        "\n"
        "struct hst {\n"
        "    float rs, vt1, vt2, bt1, bt2, es;\n"
        "};\n"
        "\n"
        "// ---------------------------------------------------------------------------\n"
        "// Pointwise physics (mirrors src/cpu_mhd.c operation for operation)\n"
        "// ---------------------------------------------------------------------------\n"
        "\n"
        "static inline float fast_speed(float g, float p, float r, float bn, float b2)\n"
        "{\n"
        "    const float a2 = g * p / r;\n"
        "    const float s = a2 + b2 / r;\n"
        "    const float q = 4.0f * (a2 / s) * ((bn * bn / r) / s);\n"
        "    const float cf2 = 0.5f * s * (1.0f + sqrt(max(1.0f - q, 0.0f)));\n"
        "    return sqrt(cf2);\n"
        "}\n"
        "\n"
        "static inline float euler_energy(thread const prim &s, float gm1inv)\n"
        "{\n"
        "    return s.p * gm1inv +\n"
        "           0.5f * s.r * (s.vn * s.vn + s.vt1 * s.vt1 + s.vt2 * s.vt2);\n"
        "}\n"
        "\n"
        "static inline void euler_phys(thread const prim &s, float e, thread flx &f)\n"
        "{\n"
        "    const float m = s.r * s.vn;\n"
        "    f.fr = m;\n"
        "    f.fmn = m * s.vn + s.p;\n"
        "    f.fmt1 = m * s.vt1;\n"
        "    f.fmt2 = m * s.vt2;\n"
        "    f.fe = (e + s.p) * s.vn;\n"
        "    f.fbt1 = 0.0f;\n"
        "    f.fbt2 = 0.0f;\n"
        "}\n"
        "\n"
        "static inline void hllc_star(thread const prim &s, float e, float S, float SM,\n"
        "                             float ps, thread flx &f)\n"
        "{\n"
        "    euler_phys(s, e, f);\n"
        "    const float d = s.r * (S - s.vn);\n"
        "    const float rs = d / (S - SM);\n"
        "    const float es = ((S - s.vn) * e - s.p * s.vn + ps * SM) / (S - SM);\n"
        "    f.fr += S * (rs - s.r);\n"
        "    f.fmn += S * (rs * SM - s.r * s.vn);\n"
        "    f.fmt1 += S * (rs * s.vt1 - s.r * s.vt1);\n"
        "    f.fmt2 += S * (rs * s.vt2 - s.r * s.vt2);\n"
        "    f.fe += S * (es - e);\n"
        "}\n"
        "\n"
        "static flx hllc(thread const prim &L, thread const prim &R, float g, int ws,\n"
        "                thread float &smax)\n"
        "{\n"
        "    const float gm1inv = 1.0f / (g - 1.0f);\n"
        "    const float eL = euler_energy(L, gm1inv);\n"
        "    const float eR = euler_energy(R, gm1inv);\n"
        "    const float cL = sqrt(g * L.p / L.r);\n"
        "    const float cR = sqrt(g * R.p / R.r);\n"
        "    float SL, SR;\n"
        "    if (ws == 1) {\n"
        "        SL = min(L.vn - cL, R.vn - cR);\n"
        "        SR = max(L.vn + cL, R.vn + cR);\n"
        "    } else {\n"
        "        const float sl = sqrt(L.r), sr = sqrt(R.r);\n"
        "        const float inv = 1.0f / (sl + sr);\n"
        "        const float un = (sl * L.vn + sr * R.vn) * inv;\n"
        "        const float u1 = (sl * L.vt1 + sr * R.vt1) * inv;\n"
        "        const float u2 = (sl * L.vt2 + sr * R.vt2) * inv;\n"
        "        const float hL = (eL + L.p) / L.r;\n"
        "        const float hR = (eR + R.p) / R.r;\n"
        "        const float h = (sl * hL + sr * hR) * inv;\n"
        "        const float c2 = (g - 1.0f) * (h - 0.5f * (un * un + u1 * u1 + u2 * u2));\n"
        "        const float c = sqrt(max(c2, 0.0f));\n"
        "        SL = min(L.vn - cL, un - c);\n"
        "        SR = max(R.vn + cR, un + c);\n"
        "    }\n"
        "    smax = max(abs(SL), abs(SR));\n"
        "    flx f;\n"
        "    if (SL >= 0.0f) {\n"
        "        euler_phys(L, eL, f);\n"
        "        return f;\n"
        "    }\n"
        "    if (SR <= 0.0f) {\n"
        "        euler_phys(R, eR, f);\n"
        "        return f;\n"
        "    }\n"
        "    const float dL = L.r * (SL - L.vn);\n"
        "    const float dR = R.r * (SR - R.vn);\n"
        "    const float den = dR - dL;\n"
        "    const float SM = (dR * R.vn - dL * L.vn - (R.p - L.p)) / den;\n"
        "    const float ps = (dR * L.p - dL * R.p + dL * dR * (R.vn - L.vn)) / den;\n"
        "    if (SM >= 0.0f) {\n"
        "        hllc_star(L, eL, SL, SM, ps, f);\n"
        "    } else {\n"
        "        hllc_star(R, eR, SR, SM, ps, f);\n"
        "    }\n"
        "    return f;\n"
        "}\n"
        "\n"
        "static inline void mhd_phys(thread const prim &s, float e, float pt,\n"
        "                            thread flx &f)\n"
        "{\n"
        "    const float m = s.r * s.vn;\n"
        "    const float vb = s.vn * s.bn + s.vt1 * s.bt1 + s.vt2 * s.bt2;\n"
        "    f.fr = m;\n"
        "    f.fmn = m * s.vn + pt - s.bn * s.bn;\n"
        "    f.fmt1 = m * s.vt1 - s.bn * s.bt1;\n"
        "    f.fmt2 = m * s.vt2 - s.bn * s.bt2;\n"
        "    f.fe = (e + pt) * s.vn - s.bn * vb;\n"
        "    f.fbt1 = s.bt1 * s.vn - s.bn * s.vt1;\n"
        "    f.fbt2 = s.bt2 * s.vn - s.bn * s.vt2;\n"
        "}\n"
        "\n"
        "static inline hst hlld_star(thread const prim &s, float e, float pt, float S,\n"
        "                            float SM, float pts)\n"
        "{\n"
        "    hst o;\n"
        "    const float bn = s.bn;\n"
        "    const float d = s.r * (S - s.vn);\n"
        "    o.rs = d / (S - SM);\n"
        "    const float den = d * (S - SM) - bn * bn;\n"
        "    const float mag = abs(d * (S - SM)) + bn * bn;\n"
        "    if (abs(den) <= MHD_DEGEN_REL * mag) {\n"
        "        o.vt1 = s.vt1;\n"
        "        o.vt2 = s.vt2;\n"
        "        o.bt1 = s.bt1;\n"
        "        o.bt2 = s.bt2;\n"
        "    } else {\n"
        "        const float inv = 1.0f / den;\n"
        "        const float t = bn * (SM - s.vn) * inv;\n"
        "        const float fb = (d * (S - s.vn) - bn * bn) * inv;\n"
        "        o.vt1 = s.vt1 - s.bt1 * t;\n"
        "        o.vt2 = s.vt2 - s.bt2 * t;\n"
        "        o.bt1 = s.bt1 * fb;\n"
        "        o.bt2 = s.bt2 * fb;\n"
        "    }\n"
        "    const float vb = s.vn * bn + s.vt1 * s.bt1 + s.vt2 * s.bt2;\n"
        "    const float vbs = SM * bn + o.vt1 * o.bt1 + o.vt2 * o.bt2;\n"
        "    o.es = ((S - s.vn) * e - pt * s.vn + pts * SM + bn * (vb - vbs)) / (S - SM);\n"
        "    return o;\n"
        "}\n"
        "\n"
        "static inline void hlld_add(thread const prim &s, float e, float S, float SM,\n"
        "                            thread const hst &st, thread flx &f)\n"
        "{\n"
        "    f.fr += S * (st.rs - s.r);\n"
        "    f.fmn += S * (st.rs * SM - s.r * s.vn);\n"
        "    f.fmt1 += S * (st.rs * st.vt1 - s.r * s.vt1);\n"
        "    f.fmt2 += S * (st.rs * st.vt2 - s.r * s.vt2);\n"
        "    f.fe += S * (st.es - e);\n"
        "    f.fbt1 += S * (st.bt1 - s.bt1);\n"
        "    f.fbt2 += S * (st.bt2 - s.bt2);\n"
        "}\n"
        "\n"
        "static inline void hlld_add2(float sw, float SM, thread const hst &ss,\n"
        "                             thread const hst &s1, thread flx &f)\n"
        "{\n"
        "    f.fr += sw * (ss.rs - s1.rs);\n"
        "    f.fmn += sw * (ss.rs * SM - s1.rs * SM);\n"
        "    f.fmt1 += sw * (ss.rs * ss.vt1 - s1.rs * s1.vt1);\n"
        "    f.fmt2 += sw * (ss.rs * ss.vt2 - s1.rs * s1.vt2);\n"
        "    f.fe += sw * (ss.es - s1.es);\n"
        "    f.fbt1 += sw * (ss.bt1 - s1.bt1);\n"
        "    f.fbt2 += sw * (ss.bt2 - s1.bt2);\n"
        "}\n"
        "\n"
        "static flx hlld(thread const prim &L, thread const prim &R, float g, int ws,\n"
        "                thread float &smax)\n"
        "{\n"
        "    const float gm1inv = 1.0f / (g - 1.0f);\n"
        "    const float bn = L.bn;\n"
        "    const float b2L = bn * bn + L.bt1 * L.bt1 + L.bt2 * L.bt2;\n"
        "    const float b2R = bn * bn + R.bt1 * R.bt1 + R.bt2 * R.bt2;\n"
        "    const float eL = euler_energy(L, gm1inv) + 0.5f * b2L;\n"
        "    const float eR = euler_energy(R, gm1inv) + 0.5f * b2R;\n"
        "    const float ptL = L.p + 0.5f * b2L;\n"
        "    const float ptR = R.p + 0.5f * b2R;\n"
        "    const float cfL = fast_speed(g, L.p, L.r, bn, b2L);\n"
        "    const float cfR = fast_speed(g, R.p, R.r, bn, b2R);\n"
        "    float SL, SR;\n"
        "    if (ws == 1) {\n"
        "        SL = min(L.vn - cfL, R.vn - cfR);\n"
        "        SR = max(L.vn + cfL, R.vn + cfR);\n"
        "    } else {\n"
        "        const float cmax = max(cfL, cfR);\n"
        "        SL = min(L.vn, R.vn) - cmax;\n"
        "        SR = max(L.vn, R.vn) + cmax;\n"
        "    }\n"
        "    smax = max(abs(SL), abs(SR));\n"
        "    flx f;\n"
        "    if (SL >= 0.0f) {\n"
        "        mhd_phys(L, eL, ptL, f);\n"
        "        return f;\n"
        "    }\n"
        "    if (SR <= 0.0f) {\n"
        "        mhd_phys(R, eR, ptR, f);\n"
        "        return f;\n"
        "    }\n"
        "    const float dL = L.r * (SL - L.vn);\n"
        "    const float dR = R.r * (SR - R.vn);\n"
        "    const float den = dR - dL;\n"
        "    const float SM = (dR * R.vn - dL * L.vn - (ptR - ptL)) / den;\n"
        "    const float pts = (dR * ptL - dL * ptR + dL * dR * (R.vn - L.vn)) / den;\n"
        "    const hst sL = hlld_star(L, eL, ptL, SL, SM, pts);\n"
        "    const hst sR = hlld_star(R, eR, ptR, SR, SM, pts);\n"
        "    const float sqL = sqrt(sL.rs), sqR = sqrt(sR.rs);\n"
        "    const float abn = abs(bn);\n"
        "    const float SLs = SM - abn / sqL;\n"
        "    const float SRs = SM + abn / sqR;\n"
        "    if (SLs >= 0.0f) {\n"
        "        mhd_phys(L, eL, ptL, f);\n"
        "        hlld_add(L, eL, SL, SM, sL, f);\n"
        "        return f;\n"
        "    }\n"
        "    if (SRs <= 0.0f) {\n"
        "        mhd_phys(R, eR, ptR, f);\n"
        "        hlld_add(R, eR, SR, SM, sR, f);\n"
        "        return f;\n"
        "    }\n"
        "    const float sgn = bn >= 0.0f ? 1.0f : -1.0f;\n"
        "    const float isum = 1.0f / (sqL + sqR);\n"
        "    const float vt1s = (sqL * sL.vt1 + sqR * sR.vt1 + (sR.bt1 - sL.bt1) * sgn) * isum;\n"
        "    const float vt2s = (sqL * sL.vt2 + sqR * sR.vt2 + (sR.bt2 - sL.bt2) * sgn) * isum;\n"
        "    const float bt1s =\n"
        "        (sqL * sR.bt1 + sqR * sL.bt1 + sqL * sqR * (sR.vt1 - sL.vt1) * sgn) * isum;\n"
        "    const float bt2s =\n"
        "        (sqL * sR.bt2 + sqR * sL.bt2 + sqL * sqR * (sR.vt2 - sL.vt2) * sgn) * isum;\n"
        "    const float vbss = SM * bn + vt1s * bt1s + vt2s * bt2s;\n"
        "    if (SM >= 0.0f) {\n"
        "        const float vbs = SM * bn + sL.vt1 * sL.bt1 + sL.vt2 * sL.bt2;\n"
        "        hst ss;\n"
        "        ss.rs = sL.rs;\n"
        "        ss.vt1 = vt1s;\n"
        "        ss.vt2 = vt2s;\n"
        "        ss.bt1 = bt1s;\n"
        "        ss.bt2 = bt2s;\n"
        "        ss.es = sL.es - sqL * (vbs - vbss) * sgn;\n"
        "        mhd_phys(L, eL, ptL, f);\n"
        "        hlld_add(L, eL, SL, SM, sL, f);\n"
        "        hlld_add2(SLs, SM, ss, sL, f);\n"
        "    } else {\n"
        "        const float vbs = SM * bn + sR.vt1 * sR.bt1 + sR.vt2 * sR.bt2;\n"
        "        hst ss;\n"
        "        ss.rs = sR.rs;\n"
        "        ss.vt1 = vt1s;\n"
        "        ss.vt2 = vt2s;\n"
        "        ss.bt1 = bt1s;\n"
        "        ss.bt2 = bt2s;\n"
        "        ss.es = sR.es + sqR * (vbs - vbss) * sgn;\n"
        "        mhd_phys(R, eR, ptR, f);\n"
        "        hlld_add(R, eR, SR, SM, sR, f);\n"
        "        hlld_add2(SRs, SM, ss, sR, f);\n"
        "    }\n"
        "    return f;\n"
        "}\n"
        "\n"
        "// On values scaled by the stencil maximum every weight denominator lies in\n"
        "// [1e-30, 200] and the weight sum in [1, 1e32], inside fast::divide's\n"
        "// 2.5-ulp domain; these divisions dominated the kernel's arithmetic.\n"
        "static inline float weno5z_left(float qm2, float qm1, float q0, float qp1,\n"
        "                                float qp2)\n"
        "{\n"
        "    const float s = max(max(max(abs(qm2), abs(qm1)), max(abs(q0), abs(qp1))),\n"
        "                        abs(qp2));\n"
        "    if (!(s >= MHD_FLT_MIN)) return q0;\n"
        "    const float inv = 1.0f / s;\n"
        "    const float u0 = q0 * inv;\n"
        "    const float dm2 = qm2 * inv - u0;\n"
        "    const float dm1 = qm1 * inv - u0;\n"
        "    const float dp1 = qp1 * inv - u0;\n"
        "    const float dp2 = qp2 * inv - u0;\n"
        "    const float p0 = (2.0f * dm2 - 7.0f * dm1) * (1.0f / 6.0f);\n"
        "    const float p1 = (2.0f * dp1 - dm1) * (1.0f / 6.0f);\n"
        "    const float p2 = (5.0f * dp1 - dp2) * (1.0f / 6.0f);\n"
        "    const float a0 = dm2 - 2.0f * dm1, b0 = dm2 - 4.0f * dm1;\n"
        "    const float a1 = dm1 + dp1, b1 = dm1 - dp1;\n"
        "    const float a2 = dp2 - 2.0f * dp1, b2 = dp2 - 4.0f * dp1;\n"
        "    const float c13 = 13.0f / 12.0f;\n"
        "    const float be0 = c13 * a0 * a0 + 0.25f * b0 * b0;\n"
        "    const float be1 = c13 * a1 * a1 + 0.25f * b1 * b1;\n"
        "    const float be2 = c13 * a2 * a2 + 0.25f * b2 * b2;\n"
        "    const float tau = abs(be0 - be2);\n"
        "    const float w0 = 0.1f * (1.0f + fast::divide(tau, be0 + MHD_WENO_EPS));\n"
        "    const float w1 = 0.6f * (1.0f + fast::divide(tau, be1 + MHD_WENO_EPS));\n"
        "    const float w2 = 0.3f * (1.0f + fast::divide(tau, be2 + MHD_WENO_EPS));\n"
        "    const float corr = fast::divide(w0 * p0 + w1 * p1 + w2 * p2, w0 + w1 + w2);\n"
        "    return q0 + corr * s;\n"
        "}\n"
        "\n"
        "static inline float limited_slope(float dm, float dp, int method)\n"
        "{\n"
        "    const bool same = (dm > 0.0f && dp > 0.0f) || (dm < 0.0f && dp < 0.0f);\n"
        "    if (!same) return 0.0f;\n"
        "    if (method == 2) return dm > 0.0f ? min(dm, dp) : max(dm, dp);\n"
        "    if (method == 3) return 2.0f * dm * dp / (dm + dp);\n"
        "    const float m = min(min(2.0f * abs(dm), 2.0f * abs(dp)), 0.5f * abs(dm + dp));\n"
        "    return dm > 0.0f ? m : -m;\n"
        "}\n"
        "\n"
        "static inline float muscl_left(float qm1, float q0, float qp1, int method)\n"
        "{\n"
        "    const float s = max(max(abs(qm1), abs(q0)), abs(qp1));\n"
        "    if (!(s >= MHD_FLT_MIN)) return q0;\n"
        "    const float inv = 1.0f / s;\n"
        "    const float u0 = q0 * inv;\n"
        "    const float dm = u0 - qm1 * inv;\n"
        "    const float dp = qp1 * inv - u0;\n"
        "    return q0 + (0.5f * limited_slope(dm, dp, method)) * s;\n"
        "}\n"
        "\n"
        "static inline void recon_pair(thread const float *q, int method,\n"
        "                              thread float &l, thread float &r)\n"
        "{\n"
        "    if (method == 0) {\n"
        "        l = weno5z_left(q[0], q[1], q[2], q[3], q[4]);\n"
        "        r = weno5z_left(q[5], q[4], q[3], q[2], q[1]);\n"
        "    } else {\n"
        "        l = muscl_left(q[1], q[2], q[3], method);\n"
        "        r = muscl_left(q[4], q[3], q[2], method);\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline int map_cell(int i, int n, int bc, thread int &refl)\n"
        "{\n"
        "    refl = 0;\n"
        "    if (i >= 0 && i < n) return i;\n"
        "    if (bc == 0) {\n"
        "        const int m = i % n;\n"
        "        return m < 0 ? m + n : m;\n"
        "    }\n"
        "    if (bc == 1) return i < 0 ? 0 : n - 1;\n"
        "    refl = 1;\n"
        "    int m = i < 0 ? (-1 - i) : (2 * n - 1 - i);\n"
        "    if (m < 0) m = 0;\n"
        "    if (m >= n) m = n - 1;\n"
        "    return m;\n"
        "}\n"
        "\n"
        "static inline bool all_finite(thread const float *v, uint n)\n"
        "{\n"
        "    for (uint i = 0u; i < n; i++) {\n"
        "        if (!isfinite(v[i])) return false;\n"
        "    }\n"
        "    return true;\n"
        "}\n"
        "\n"
        "static inline uint cons_to_prim(thread const float *u, bool m, float bn,\n"
        "                                float g, thread prim &s)\n"
        "{\n"
        "    s.r = u[0];\n"
        "    if (!(s.r > 0.0f)) return MHD_ERR_RANGE;\n"
        "    const float inv = 1.0f / s.r;\n"
        "    s.vn = u[1] * inv;\n"
        "    s.vt1 = u[2] * inv;\n"
        "    s.vt2 = u[3] * inv;\n"
        "    const float ke = 0.5f * (u[1] * s.vn + u[2] * s.vt1 + u[3] * s.vt2);\n"
        "    float bm = 0.0f;\n"
        "    if (m) {\n"
        "        s.bn = bn;\n"
        "        s.bt1 = u[6];\n"
        "        s.bt2 = u[7];\n"
        "        bm = 0.5f * (u[5] * u[5] + u[6] * u[6] + u[7] * u[7]);\n"
        "    } else {\n"
        "        s.bn = 0.0f;\n"
        "        s.bt1 = 0.0f;\n"
        "        s.bt2 = 0.0f;\n"
        "    }\n"
        "    s.p = (g - 1.0f) * (u[4] - ke - bm);\n"
        "    if (!isfinite(s.vn) || !isfinite(s.vt1) || !isfinite(s.vt2) ||\n"
        "        !isfinite(s.p) || !(s.p > 0.0f)) {\n"
        "        return MHD_ERR_RANGE;\n"
        "    }\n"
        "    return 0u;\n"
        "}\n"
        "\n"
        "// ---------------------------------------------------------------------------\n"
        "// 1. Batched Riemann fluxes and 2. interface reconstruction\n"
        "// ---------------------------------------------------------------------------\n"
        "\n"
        "kernel void mhd_zero(device uint *x [[buffer(0)]],\n"
        "                     constant uint &n [[buffer(1)]],\n"
        "                     uint tid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (tid < n) x[tid] = 0u;\n"
        "}\n"
        "\n"
        "kernel void mhd_riemann(device const float *ul [[buffer(0)]],\n"
        "                        device const float *ur [[buffer(1)]],\n"
        "                        device float *fo [[buffer(2)]],\n"
        "                        device atomic_uint *red [[buffer(3)]],\n"
        "                        constant mhd_rp &p [[buffer(4)]],\n"
        "                        uint tid [[thread_position_in_grid]])\n"
        "{\n"
        "    float sp = 0.0f;\n"
        "    uint e = 0u;\n"
        "    if (tid < p.n) {\n"
        "        const bool m = p.solver == 1u;\n"
        "        const uint nv = m ? 8u : 5u;\n"
        "        float a[8], b[8];\n"
        "        for (uint v = 0u; v < nv; v++) {\n"
        "            a[v] = ul[tid * nv + v];\n"
        "            b[v] = ur[tid * nv + v];\n"
        "        }\n"
        "        if (!all_finite(a, nv) || !all_finite(b, nv)) {\n"
        "            e = MHD_ERR_NF;\n"
        "        } else {\n"
        "            const float bn = m ? 0.5f * a[5] + 0.5f * b[5] : 0.0f;\n"
        "            prim L, R;\n"
        "            e = cons_to_prim(a, m, bn, p.gamma, L);\n"
        "            e |= cons_to_prim(b, m, bn, p.gamma, R);\n"
        "            if (e == 0u) {\n"
        "                float s = 0.0f;\n"
        "                const flx f = m ? hlld(L, R, p.gamma, int(p.ws), s)\n"
        "                                : hllc(L, R, p.gamma, int(p.ws), s);\n"
        "                float o[8];\n"
        "                o[0] = f.fr;\n"
        "                o[1] = f.fmn;\n"
        "                o[2] = f.fmt1;\n"
        "                o[3] = f.fmt2;\n"
        "                o[4] = f.fe;\n"
        "                o[5] = 0.0f;\n"
        "                o[6] = f.fbt1;\n"
        "                o[7] = f.fbt2;\n"
        "                for (uint v = 0u; v < nv; v++) fo[tid * nv + v] = o[v];\n"
        "                if (!all_finite(o, nv) || !isfinite(s)) {\n"
        "                    e = MHD_ERR_RANGE;\n"
        "                } else {\n"
        "                    sp = s;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (e != 0u) atomic_fetch_or_explicit(&red[0], e, memory_order_relaxed);\n"
        "    const float mx = simd_max(sp);\n"
        "    if (simd_is_first() && mx > 0.0f) {\n"
        "        atomic_fetch_max_explicit(&red[1], as_type<uint>(mx),\n"
        "                                  memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mhd_red_sum(device const uint *red [[buffer(0)]],\n"
        "                        device float *sum [[buffer(1)]],\n"
        "                        uint tid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (tid != 0u) return;\n"
        "    const uint e = red[0];\n"
        "    sum[0] = as_type<float>(red[1]);\n"
        "    sum[1] = 0.0f;\n"
        "    sum[2] = 0.0f;\n"
        "    sum[3] = (e & MHD_ERR_NF) != 0u ? 1.0f\n"
        "                                    : ((e & MHD_ERR_RANGE) != 0u ? 2.0f : 0.0f);\n"
        "}\n"
        "\n"
        "kernel void mhd_recon(device const float *q [[buffer(0)]],\n"
        "                      device float *ql [[buffer(1)]],\n"
        "                      device float *qr [[buffer(2)]],\n"
        "                      device atomic_uint *red [[buffer(3)]],\n"
        "                      constant mhd_cp &p [[buffer(4)]],\n"
        "                      uint f [[thread_position_in_grid]])\n"
        "{\n"
        "    if (f >= p.count) return;\n"
        "    uint3 ex = uint3(p.nx, p.ny, p.nz);\n"
        "    ex[p.axis] += 1u;\n"
        "    const uint3 pos = uint3(f % ex.x, (f / ex.x) % ex.y, f / (ex.x * ex.y));\n"
        "    const uint3 n = uint3(p.nx, p.ny, p.nz);\n"
        "    const int na = int(n[p.axis]);\n"
        "    uint cell[6];\n"
        "    bool refl[6];\n"
        "    for (int k = 0; k < 6; k++) {\n"
        "        uint3 c = pos;\n"
        "        int rr = 0;\n"
        "        c[p.axis] = uint(map_cell(int(pos[p.axis]) - 3 + k, na, int(p.bc), rr));\n"
        "        refl[k] = rr != 0;\n"
        "        cell[k] = (c.z * p.ny + c.y) * p.nx + c.x;\n"
        "    }\n"
        "    uint e = 0u;\n"
        "    for (uint v = 0u; v < p.nv; v++) {\n"
        "        const float sgn = ((p.mask >> v) & 1u) != 0u ? -1.0f : 1.0f;\n"
        "        float s[6];\n"
        "        for (int k = 0; k < 6; k++) {\n"
        "            const float x = q[cell[k] * p.nv + v];\n"
        "            if (!isfinite(x)) e |= MHD_ERR_NF;\n"
        "            s[k] = refl[k] ? sgn * x : x;\n"
        "        }\n"
        "        float l, r;\n"
        "        recon_pair(s, int(p.method), l, r);\n"
        "        ql[f * p.nv + v] = l;\n"
        "        qr[f * p.nv + v] = r;\n"
        "        if (!isfinite(l) || !isfinite(r)) e |= MHD_ERR_RANGE;\n"
        "    }\n"
        "    if (e != 0u) atomic_fetch_or_explicit(&red[0], e, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "// ---------------------------------------------------------------------------\n"
        "// 3. and 4. SSPRK3 finite-volume steppers. Per-grid control words in ctl:\n"
        "// [0,nb) error bits, [nb,2nb) halt, [2nb,3nb) max signal speed (float bits),\n"
        "// [3nb,4nb) dt, [4nb,5nb) t, [5nb,6nb) div max|B|, [6nb,7nb) div scaled max.\n"
        "// ---------------------------------------------------------------------------\n"
        "\n"
        "static inline int bc_of(constant mhd_sp &p, int a)\n"
        "{\n"
        "    return a == 0 ? p.bcx : (a == 1 ? p.bcy : p.bcz);\n"
        "}\n"
        "\n"
        "static inline float inv_d_of(constant mhd_sp &p, int a)\n"
        "{\n"
        "    return a == 0 ? p.idx : (a == 1 ? p.idy : p.idz);\n"
        "}\n"
        "\n"
        "static inline uint foff_of(constant mhd_sp &p, int a)\n"
        "{\n"
        "    return a == 0 ? 0u : (a == 1 ? p.foff1 : p.foff2);\n"
        "}\n"
        "\n"
        "static inline uint ne_of(constant mhd_sp &p, int a)\n"
        "{\n"
        "    return a == 0 ? p.ne0 : (a == 1 ? p.ne1 : p.ne2);\n"
        "}\n"
        "\n"
        "static inline uint nf_of(constant mhd_sp &p, int a)\n"
        "{\n"
        "    return a == 0 ? p.nf0 : (a == 1 ? p.nf1 : p.nf2);\n"
        "}\n"
        "\n"
        "static inline uint3 unflat(uint i, uint3 e)\n"
        "{\n"
        "    return uint3(i % e.x, (i / e.x) % e.y, i / (e.x * e.y));\n"
        "}\n"
        "\n"
        "static inline uint flat(uint3 c, uint3 e)\n"
        "{\n"
        "    return (c.z * e.y + c.y) * e.x + c.x;\n"
        "}\n"
        "\n"
        "// Face of orientation a at c; the periodic upper face reads face 0.\n"
        "static inline uint face_idx(constant mhd_sp &p, int a, uint3 c)\n"
        "{\n"
        "    const uint3 n = uint3(p.nx, p.ny, p.nz);\n"
        "    uint3 e = n;\n"
        "    e[a] += 1u;\n"
        "    uint3 q = c;\n"
        "    if (bc_of(p, a) == 0 && q[a] == n[a]) q[a] = 0u;\n"
        "    return foff_of(p, a) + flat(q, e);\n"
        "}\n"
        "\n"
        "static inline uint edge_idx(constant mhd_sp &p, int a, uint3 c)\n"
        "{\n"
        "    uint3 e = uint3(p.nx, p.ny, p.nz) + 1u;\n"
        "    e[a] -= 1u;\n"
        "    return flat(c, e);\n"
        "}\n"
        "\n"
        "static inline uint cell_prim(device const float *u, device const float *b,\n"
        "                             constant mhd_sp &p, uint3 c, bool m,\n"
        "                             bool input_check, thread float *w,\n"
        "                             thread float &speed, bool want)\n"
        "{\n"
        "    const uint ci = (c.z * p.ny + c.y) * p.nx + c.x;\n"
        "    const uint nf_err = input_check ? MHD_ERR_NF : MHD_ERR_RANGE;\n"
        "    uint e = 0u;\n"
        "    float s[5];\n"
        "    for (uint v = 0u; v < 5u; v++) {\n"
        "        s[v] = u[ci * 5u + v];\n"
        "        if (!isfinite(s[v])) e = nf_err;\n"
        "    }\n"
        "    float bc[3] = {0.0f, 0.0f, 0.0f};\n"
        "    if (m) {\n"
        "        for (int a = 0; a < 3; a++) {\n"
        "            uint3 up = c;\n"
        "            up[a] += 1u;\n"
        "            const float lo = b[face_idx(p, a, c)];\n"
        "            const float hi = b[face_idx(p, a, up)];\n"
        "            if (!isfinite(lo) || !isfinite(hi)) e = nf_err;\n"
        "            bc[a] = 0.5f * lo + 0.5f * hi;\n"
        "        }\n"
        "    }\n"
        "    const float g = p.gamma;\n"
        "    const float r = s[0];\n"
        "    const float inv = 1.0f / r;\n"
        "    const float vx = s[1] * inv, vy = s[2] * inv, vz = s[3] * inv;\n"
        "    const float ke = 0.5f * (s[1] * vx + s[2] * vy + s[3] * vz);\n"
        "    const float b2 = bc[0] * bc[0] + bc[1] * bc[1] + bc[2] * bc[2];\n"
        "    const float pr = (g - 1.0f) * (s[4] - ke - 0.5f * b2);\n"
        "    w[0] = r;\n"
        "    w[1] = vx;\n"
        "    w[2] = vy;\n"
        "    w[3] = vz;\n"
        "    w[4] = pr;\n"
        "    w[5] = bc[0];\n"
        "    w[6] = bc[1];\n"
        "    w[7] = bc[2];\n"
        "    if (e != 0u) return e;\n"
        "    if (!(r > 0.0f) || !(pr > 0.0f) || !isfinite(pr) || !isfinite(vx) ||\n"
        "        !isfinite(vy) || !isfinite(vz) || !isfinite(b2)) {\n"
        "        return MHD_ERR_RANGE;\n"
        "    }\n"
        "    if (want) {\n"
        "        const float v[3] = {vx, vy, vz};\n"
        "        float sp = 0.0f;\n"
        "        for (int a = 0; a < 3; a++) {\n"
        "            const float ca = m ? fast_speed(g, pr, r, bc[a], b2) : sqrt(g * pr / r);\n"
        "            sp += (abs(v[a]) + ca) * inv_d_of(p, a);\n"
        "        }\n"
        "        if (!isfinite(sp)) return MHD_ERR_RANGE;\n"
        "        speed = sp;\n"
        "    }\n"
        "    return 0u;\n"
        "}\n"
        "\n"
        "kernel void mhd_prim(device const float *u [[buffer(0)]],\n"
        "                     device const float *b [[buffer(1)]],\n"
        "                     device float *W [[buffer(2)]],\n"
        "                     device atomic_uint *ctl [[buffer(3)]],\n"
        "                     constant mhd_sp &p [[buffer(4)]],\n"
        "                     uint tid [[thread_position_in_grid]])\n"
        "{\n"
        "    const bool active = tid < p.ncell * p.nb;\n"
        "    const uint g = active ? tid / p.ncell : 0u;\n"
        "    const uint i = tid - g * p.ncell;\n"
        "    bool run = active;\n"
        "    if (run) {\n"
        "        run = atomic_load_explicit(&ctl[p.nb + g], memory_order_relaxed) == 0u;\n"
        "    }\n"
        "    const bool m = p.mhd != 0u;\n"
        "    float sp = 0.0f;\n"
        "    uint e = 0u;\n"
        "    if (run) {\n"
        "        const uint3 c = unflat(i, uint3(p.nx, p.ny, p.nz));\n"
        "        float w[8];\n"
        "        float s = 0.0f;\n"
        "        e = cell_prim(u + g * p.ncell * 5u, b + (m ? g * p.nface : 0u), p, c,\n"
        "                      m, p.is_init != 0u, w, s, p.want_speed != 0u);\n"
        "        const uint nw = m ? 8u : 5u;\n"
        "        device float *wo = W + (g * p.ncell + i) * nw;\n"
        "        for (uint v = 0u; v < nw; v++) wo[v] = w[v];\n"
        "        if (e == 0u) sp = s;\n"
        "    }\n"
        "    if (e != 0u) atomic_fetch_or_explicit(&ctl[g], e, memory_order_relaxed);\n"
        "    if (p.want_speed != 0u) {\n"
        "        const uint g0 = simd_broadcast_first(g);\n"
        "        if (simd_all(g == g0)) {\n"
        "            const float mx = simd_max(sp);\n"
        "            if (simd_is_first() && mx > 0.0f) {\n"
        "                atomic_fetch_max_explicit(&ctl[2u * p.nb + g0], as_type<uint>(mx),\n"
        "                                          memory_order_relaxed);\n"
        "            }\n"
        "        } else if (sp > 0.0f) {\n"
        "            atomic_fetch_max_explicit(&ctl[2u * p.nb + g], as_type<uint>(sp),\n"
        "                                      memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mhd_ctl(device uint *ctl [[buffer(0)]],\n"
        "                    constant mhd_sp &p [[buffer(1)]],\n"
        "                    uint g [[thread_position_in_grid]])\n"
        "{\n"
        "    if (g >= p.nb || ctl[p.nb + g] != 0u) return;\n"
        "    uint e = ctl[g];\n"
        "    if (e == 0u && p.stage == 0u) {\n"
        "        float dt = p.dt_fixed;\n"
        "        if (!(dt > 0.0f)) {\n"
        "            dt = p.cfl / as_type<float>(ctl[2u * p.nb + g]);\n"
        "            ctl[2u * p.nb + g] = 0u;\n"
        "        }\n"
        "        const float t_next = as_type<float>(ctl[4u * p.nb + g]) + dt;\n"
        "        if (!(isfinite(dt) && dt > 0.0f && isfinite(t_next))) {\n"
        "            e |= MHD_ERR_RANGE;\n"
        "            ctl[g] = e;\n"
        "        } else {\n"
        "            ctl[3u * p.nb + g] = as_type<uint>(dt);\n"
        "            ctl[4u * p.nb + g] = as_type<uint>(t_next);\n"
        "        }\n"
        "    }\n"
        "    if (e != 0u) ctl[p.nb + g] = 1u;\n"
        "}\n"
        "\n"
        "static inline bool pos_ok(thread const float *w)\n"
        "{\n"
        "    return isfinite(w[0]) && isfinite(w[4]) && w[0] > 0.0f && w[4] > 0.0f;\n"
        "}\n"
        "\n"
        "template <int A, bool M>\n"
        "static inline void flux_body(device const float *W, device const float *b,\n"
        "                             device float *F, device const uint *ctl,\n"
        "                             constant mhd_sp &p, uint tid)\n"
        "{\n"
        "    const uint nfa = nf_of(p, A);\n"
        "    if (tid >= nfa * p.nb) return;\n"
        "    const uint g = tid / nfa;\n"
        "    const uint i = tid - g * nfa;\n"
        "    if (ctl[p.nb + g] != 0u) return;\n"
        "    const uint3 n = uint3(p.nx, p.ny, p.nz);\n"
        "    uint3 e = n;\n"
        "    e[A] += 1u;\n"
        "    const uint3 fc = unflat(i, e);\n"
        "    constexpr int T1 = (A + 1) % 3;\n"
        "    constexpr int T2 = (A + 2) % 3;\n"
        "    constexpr uint NW = M ? 8u : 5u;\n"
        "    constexpr int NREC = M ? 7 : 5;\n"
        "    const int slot[7] = {0, 1 + A, 1 + T1, 1 + T2, 4, 5 + T1, 5 + T2};\n"
        "    const int bc = bc_of(p, A);\n"
        "    device const float *Wg = W + g * p.ncell * NW;\n"
        "    uint cell[6];\n"
        "    bool refl[6];\n"
        "    for (int k = 0; k < 6; k++) {\n"
        "        uint3 c = fc;\n"
        "        int rr = 0;\n"
        "        c[A] = uint(map_cell(int(fc[A]) - 3 + k, int(n[A]), bc, rr));\n"
        "        refl[k] = rr != 0;\n"
        "        cell[k] = flat(c, n);\n"
        "    }\n"
        "    float lw[7], rw[7];\n"
        "    for (int v = 0; v < NREC; v++) {\n"
        "        float s[6];\n"
        "        for (int k = 0; k < 6; k++) {\n"
        "            const float x = Wg[cell[k] * NW + uint(slot[v])];\n"
        "            s[k] = (refl[k] && v == 1) ? -x : x;\n"
        "        }\n"
        "        recon_pair(s, int(p.recon), lw[v], rw[v]);\n"
        "    }\n"
        "    if (!pos_ok(lw)) {\n"
        "        for (int v = 0; v < NREC; v++) {\n"
        "            const float x = Wg[cell[2] * NW + uint(slot[v])];\n"
        "            lw[v] = (refl[2] && v == 1) ? -x : x;\n"
        "        }\n"
        "    }\n"
        "    if (!pos_ok(rw)) {\n"
        "        for (int v = 0; v < NREC; v++) {\n"
        "            const float x = Wg[cell[3] * NW + uint(slot[v])];\n"
        "            rw[v] = (refl[3] && v == 1) ? -x : x;\n"
        "        }\n"
        "    }\n"
        "    prim L, R;\n"
        "    L.r = lw[0]; L.vn = lw[1]; L.vt1 = lw[2]; L.vt2 = lw[3]; L.p = lw[4];\n"
        "    R.r = rw[0]; R.vn = rw[1]; R.vt1 = rw[2]; R.vt2 = rw[3]; R.p = rw[4];\n"
        "    L.bn = 0.0f; L.bt1 = 0.0f; L.bt2 = 0.0f;\n"
        "    R.bn = 0.0f; R.bt1 = 0.0f; R.bt2 = 0.0f;\n"
        "    float smax = 0.0f;\n"
        "    flx f;\n"
        "    if (M) {\n"
        "        const float bn = b[g * p.nface + face_idx(p, A, fc)];\n"
        "        L.bn = bn;\n"
        "        R.bn = bn;\n"
        "        L.bt1 = lw[5];\n"
        "        L.bt2 = lw[6];\n"
        "        R.bt1 = rw[5];\n"
        "        R.bt2 = rw[6];\n"
        "        f = hlld(L, R, p.gamma, p.ws, smax);\n"
        "    } else {\n"
        "        f = hllc(L, R, p.gamma, p.ws, smax);\n"
        "    }\n"
        "    float mo[3];\n"
        "    mo[A] = f.fmn;\n"
        "    mo[T1] = f.fmt1;\n"
        "    mo[T2] = f.fmt2;\n"
        "    constexpr uint NF = M ? 7u : 5u;\n"
        "    device float *o = F + (g * nfa + i) * NF;\n"
        "    o[0] = f.fr;\n"
        "    o[1] = mo[0];\n"
        "    o[2] = mo[1];\n"
        "    o[3] = mo[2];\n"
        "    o[4] = f.fe;\n"
        "    if (M) {\n"
        "        o[5] = f.fbt2;\n"
        "        o[6] = -f.fbt1;\n"
        "    }\n"
        "}\n"
        "\n"
        "#define MHD_FLUX_ARGS                                                         \\\n"
        "    device const float *W [[buffer(0)]], device const float *b [[buffer(1)]], \\\n"
        "        device float *F [[buffer(2)]], device const uint *ctl [[buffer(3)]],  \\\n"
        "        constant mhd_sp &p [[buffer(4)]], uint tid [[thread_position_in_grid]]\n"
        "\n"
        "kernel void mhd_flux_x_e(MHD_FLUX_ARGS) { flux_body<0, false>(W, b, F, ctl, p, tid); }\n"
        "kernel void mhd_flux_y_e(MHD_FLUX_ARGS) { flux_body<1, false>(W, b, F, ctl, p, tid); }\n"
        "kernel void mhd_flux_z_e(MHD_FLUX_ARGS) { flux_body<2, false>(W, b, F, ctl, p, tid); }\n"
        "kernel void mhd_flux_x_m(MHD_FLUX_ARGS) { flux_body<0, true>(W, b, F, ctl, p, tid); }\n"
        "kernel void mhd_flux_y_m(MHD_FLUX_ARGS) { flux_body<1, true>(W, b, F, ctl, p, tid); }\n"
        "kernel void mhd_flux_z_m(MHD_FLUX_ARGS) { flux_body<2, true>(W, b, F, ctl, p, tid); }\n"
        "\n"
        "static inline float upwind(float m, float lo, float hi)\n"
        "{\n"
        "    if (m > 0.0f) return lo;\n"
        "    if (m < 0.0f) return hi;\n"
        "    return 0.5f * (lo + hi);\n"
        "}\n"
        "\n"
        "static inline float cell_emf(device const float *w, int a)\n"
        "{\n"
        "    const int b = (a + 1) % 3, c = (a + 2) % 3;\n"
        "    return w[1 + c] * w[5 + b] - w[1 + b] * w[5 + c];\n"
        "}\n"
        "\n"
        "template <int A>\n"
        "static inline void emf_body(device const float *W, device const float *Fb,\n"
        "                            device const float *Fc, device float *E,\n"
        "                            device const uint *ctl, constant mhd_sp &p,\n"
        "                            uint tid)\n"
        "{\n"
        "    const uint nea = ne_of(p, A);\n"
        "    if (tid >= nea * p.nb) return;\n"
        "    const uint g = tid / nea;\n"
        "    const uint i = tid - g * nea;\n"
        "    if (ctl[p.nb + g] != 0u) return;\n"
        "    constexpr int B = (A + 1) % 3;\n"
        "    constexpr int C = (A + 2) % 3;\n"
        "    const uint3 n = uint3(p.nx, p.ny, p.nz);\n"
        "    uint3 ee = n + 1u;\n"
        "    ee[A] = n[A];\n"
        "    const uint3 ec = unflat(i, ee);\n"
        "    const int Ib = int(ec[B]), Ic = int(ec[C]);\n"
        "    int r = 0;\n"
        "    const uint ib0 = uint(map_cell(Ib - 1, int(n[B]), bc_of(p, B), r));\n"
        "    const uint ib1 = uint(map_cell(Ib, int(n[B]), bc_of(p, B), r));\n"
        "    const uint ic0 = uint(map_cell(Ic - 1, int(n[C]), bc_of(p, C), r));\n"
        "    const uint ic1 = uint(map_cell(Ic, int(n[C]), bc_of(p, C), r));\n"
        "    uint3 eb = n;\n"
        "    eb[B] += 1u;\n"
        "    uint3 ecf = n;\n"
        "    ecf[C] += 1u;\n"
        "    device const float *Fbg = Fb + g * nf_of(p, B) * 7u;\n"
        "    device const float *Fcg = Fc + g * nf_of(p, C) * 7u;\n"
        "    device const float *Wg = W + g * p.ncell * 8u;\n"
        "    uint3 q = uint3(0u);\n"
        "    q[A] = ec[A];\n"
        "    q[B] = uint(Ib);\n"
        "    q[C] = ic0;\n"
        "    device const float *fb0 = Fbg + flat(q, eb) * 7u;\n"
        "    q[C] = ic1;\n"
        "    device const float *fb1 = Fbg + flat(q, eb) * 7u;\n"
        "    q[C] = uint(Ic);\n"
        "    q[B] = ib0;\n"
        "    device const float *fc0 = Fcg + flat(q, ecf) * 7u;\n"
        "    q[B] = ib1;\n"
        "    device const float *fc1 = Fcg + flat(q, ecf) * 7u;\n"
        "    q[B] = ib0;\n"
        "    q[C] = ic0;\n"
        "    const float e00 = cell_emf(Wg + flat(q, n) * 8u, A);\n"
        "    q[B] = ib1;\n"
        "    const float e10 = cell_emf(Wg + flat(q, n) * 8u, A);\n"
        "    q[B] = ib0;\n"
        "    q[C] = ic1;\n"
        "    const float e01 = cell_emf(Wg + flat(q, n) * 8u, A);\n"
        "    q[B] = ib1;\n"
        "    const float e11 = cell_emf(Wg + flat(q, n) * 8u, A);\n"
        "    const float Eb0 = fb0[6], Eb1 = fb1[6];\n"
        "    const float Ec0 = fc0[5], Ec1 = fc1[5];\n"
        "    const float A1 = upwind(fb1[0], e01 - Ec0, e11 - Ec1);\n"
        "    const float A2 = upwind(fb0[0], Ec0 - e00, Ec1 - e10);\n"
        "    const float B1 = upwind(fc1[0], e10 - Eb0, e11 - Eb1);\n"
        "    const float B2 = upwind(fc0[0], Eb0 - e00, Eb1 - e01);\n"
        "    E[g * nea + i] = 0.25f * (Eb1 + Eb0 + Ec1 + Ec0) + 0.25f * (A1 - A2) +\n"
        "                     0.25f * (B1 - B2);\n"
        "}\n"
        "\n"
        "#define MHD_EMF_ARGS                                                           \\\n"
        "    device const float *W [[buffer(0)]], device const float *Fb [[buffer(1)]], \\\n"
        "        device const float *Fc [[buffer(2)]], device float *E [[buffer(3)]],   \\\n"
        "        device const uint *ctl [[buffer(4)]], constant mhd_sp &p [[buffer(5)]], \\\n"
        "        uint tid [[thread_position_in_grid]]\n"
        "\n"
        "kernel void mhd_emf_x(MHD_EMF_ARGS) { emf_body<0>(W, Fb, Fc, E, ctl, p, tid); }\n"
        "kernel void mhd_emf_y(MHD_EMF_ARGS) { emf_body<1>(W, Fb, Fc, E, ctl, p, tid); }\n"
        "kernel void mhd_emf_z(MHD_EMF_ARGS) { emf_body<2>(W, Fb, Fc, E, ctl, p, tid); }\n"
        "\n"
        "kernel void mhd_face(device const float *bs [[buffer(0)]],\n"
        "                     device const float *bb [[buffer(1)]],\n"
        "                     device float *bd [[buffer(2)]],\n"
        "                     device const float *E0 [[buffer(3)]],\n"
        "                     device const float *E1 [[buffer(4)]],\n"
        "                     device const float *E2 [[buffer(5)]],\n"
        "                     device atomic_uint *ctl [[buffer(6)]],\n"
        "                     constant mhd_sp &p [[buffer(7)]],\n"
        "                     uint tid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (tid >= p.nface * p.nb) return;\n"
        "    const uint g = tid / p.nface;\n"
        "    const uint i = tid - g * p.nface;\n"
        "    if (atomic_load_explicit(&ctl[p.nb + g], memory_order_relaxed) != 0u) return;\n"
        "    const int a = i < p.foff1 ? 0 : (i < p.foff2 ? 1 : 2);\n"
        "    const uint3 n = uint3(p.nx, p.ny, p.nz);\n"
        "    uint3 e = n;\n"
        "    e[a] += 1u;\n"
        "    const uint3 c = unflat(i - foff_of(p, a), e);\n"
        "    const bool per = bc_of(p, a) == 0;\n"
        "    if (per && c[a] == n[a]) return;\n"
        "    const float dt = as_type<float>(\n"
        "        atomic_load_explicit(&ctl[3u * p.nb + g], memory_order_relaxed));\n"
        "    const int b = (a + 1) % 3, cc = (a + 2) % 3;\n"
        "    device const float *Eb = b == 0 ? E0 : (b == 1 ? E1 : E2);\n"
        "    device const float *Ec = cc == 0 ? E0 : (cc == 1 ? E1 : E2);\n"
        "    Eb += g * ne_of(p, b);\n"
        "    Ec += g * ne_of(p, cc);\n"
        "    uint3 q = c;\n"
        "    const float ec0 = Ec[edge_idx(p, cc, q)];\n"
        "    q[b] += 1u;\n"
        "    const float ec1 = Ec[edge_idx(p, cc, q)];\n"
        "    q[b] -= 1u;\n"
        "    const float eb0 = Eb[edge_idx(p, b, q)];\n"
        "    q[cc] += 1u;\n"
        "    const float eb1 = Eb[edge_idx(p, b, q)];\n"
        "    const float rhs = -((ec1 - ec0) * inv_d_of(p, b) - (eb1 - eb0) * inv_d_of(p, cc));\n"
        "    const uint gi = g * p.nface + i;\n"
        "    const float bn = bs[gi] + dt * rhs;\n"
        "    const float out = p.first != 0u ? bn : p.a0 * bb[gi] + p.a1 * bn;\n"
        "    bd[gi] = out;\n"
        "    if (per && c[a] == 0u) {\n"
        "        uint3 up = c;\n"
        "        up[a] = n[a];\n"
        "        bd[g * p.nface + foff_of(p, a) + flat(up, e)] = out;\n"
        "    }\n"
        "    if (p.check_out != 0u && !isfinite(out)) {\n"
        "        atomic_fetch_or_explicit(&ctl[g], MHD_ERR_RANGE, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "template <bool M>\n"
        "static inline void cell_body(device const float *us, device const float *ub,\n"
        "                             device float *ud, device const float *F0,\n"
        "                             device const float *F1, device const float *F2,\n"
        "                             device const float *bd, device atomic_uint *ctl,\n"
        "                             constant mhd_sp &p, uint tid)\n"
        "{\n"
        "    if (tid >= p.ncell * p.nb) return;\n"
        "    const uint g = tid / p.ncell;\n"
        "    const uint i = tid - g * p.ncell;\n"
        "    if (atomic_load_explicit(&ctl[p.nb + g], memory_order_relaxed) != 0u) return;\n"
        "    constexpr uint NF = M ? 7u : 5u;\n"
        "    const uint3 n = uint3(p.nx, p.ny, p.nz);\n"
        "    const uint3 c = unflat(i, n);\n"
        "    const uint3 e0 = uint3(p.nx + 1u, p.ny, p.nz);\n"
        "    const uint3 e1 = uint3(p.nx, p.ny + 1u, p.nz);\n"
        "    const uint3 e2 = uint3(p.nx, p.ny, p.nz + 1u);\n"
        "    device const float *G0 = F0 + g * p.nf0 * NF;\n"
        "    device const float *G1 = F1 + g * p.nf1 * NF;\n"
        "    device const float *G2 = F2 + g * p.nf2 * NF;\n"
        "    const uint l0 = flat(c, e0) * NF, h0 = flat(c + uint3(1u, 0u, 0u), e0) * NF;\n"
        "    const uint l1 = flat(c, e1) * NF, h1 = flat(c + uint3(0u, 1u, 0u), e1) * NF;\n"
        "    const uint l2 = flat(c, e2) * NF, h2 = flat(c + uint3(0u, 0u, 1u), e2) * NF;\n"
        "    const float dt = as_type<float>(\n"
        "        atomic_load_explicit(&ctl[3u * p.nb + g], memory_order_relaxed));\n"
        "    const uint ci = (g * p.ncell + i) * 5u;\n"
        "    for (uint v = 0u; v < 5u; v++) {\n"
        "        const float div = (G0[h0 + v] - G0[l0 + v]) * p.idx +\n"
        "                          (G1[h1 + v] - G1[l1 + v]) * p.idy +\n"
        "                          (G2[h2 + v] - G2[l2 + v]) * p.idz;\n"
        "        const float un = us[ci + v] - dt * div;\n"
        "        ud[ci + v] = p.first != 0u ? un : p.a0 * ub[ci + v] + p.a1 * un;\n"
        "    }\n"
        "    if (p.check_out != 0u) {\n"
        "        float w[8];\n"
        "        float sp = 0.0f;\n"
        "        const uint e = cell_prim(ud + g * p.ncell * 5u, bd + (M ? g * p.nface : 0u),\n"
        "                                 p, c, M, false, w, sp, false);\n"
        "        if (e != 0u) atomic_fetch_or_explicit(&ctl[g], e, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "#define MHD_CELL_ARGS                                                          \\\n"
        "    device const float *us [[buffer(0)]], device const float *ub [[buffer(1)]], \\\n"
        "        device float *ud [[buffer(2)]], device const float *F0 [[buffer(3)]],  \\\n"
        "        device const float *F1 [[buffer(4)]],                                  \\\n"
        "        device const float *F2 [[buffer(5)]],                                  \\\n"
        "        device const float *bd [[buffer(6)]],                                  \\\n"
        "        device atomic_uint *ctl [[buffer(7)]],                                 \\\n"
        "        constant mhd_sp &p [[buffer(8)]], uint tid [[thread_position_in_grid]]\n"
        "\n"
        "kernel void mhd_cell_e(MHD_CELL_ARGS) { cell_body<false>(us, ub, ud, F0, F1, F2, bd, ctl, p, tid); }\n"
        "kernel void mhd_cell_m(MHD_CELL_ARGS) { cell_body<true>(us, ub, ud, F0, F1, F2, bd, ctl, p, tid); }\n"
        "\n"
        "kernel void mhd_divb(device const float *b [[buffer(0)]],\n"
        "                     device atomic_uint *ctl [[buffer(1)]],\n"
        "                     constant mhd_sp &p [[buffer(2)]],\n"
        "                     uint tid [[thread_position_in_grid]])\n"
        "{\n"
        "    const bool active = tid < p.ncell * p.nb;\n"
        "    const uint g = active ? tid / p.ncell : 0u;\n"
        "    const uint i = tid - g * p.ncell;\n"
        "    float mx = 0.0f, val = 0.0f;\n"
        "    if (active && atomic_load_explicit(&ctl[p.nb + g], memory_order_relaxed) == 0u) {\n"
        "        const uint3 c = unflat(i, uint3(p.nx, p.ny, p.nz));\n"
        "        device const float *bg = b + g * p.nface;\n"
        "        float lo[3], hi[3];\n"
        "        for (int a = 0; a < 3; a++) {\n"
        "            uint3 up = c;\n"
        "            up[a] += 1u;\n"
        "            lo[a] = bg[face_idx(p, a, c)];\n"
        "            hi[a] = bg[face_idx(p, a, up)];\n"
        "            mx = max(mx, max(abs(lo[a]), abs(hi[a])));\n"
        "        }\n"
        "        if (mx >= MHD_DIV_TINY) {\n"
        "            const float inv = 1.0f / mx;\n"
        "            float sd = 0.0f;\n"
        "            for (int a = 0; a < 3; a++) {\n"
        "                sd += (hi[a] * inv - lo[a] * inv) * (p.h * inv_d_of(p, a));\n"
        "            }\n"
        "            val = abs(sd) * (mx * 0.125f);\n"
        "        }\n"
        "    }\n"
        "    const uint g0 = simd_broadcast_first(g);\n"
        "    if (simd_all(g == g0)) {\n"
        "        const float m1 = simd_max(mx);\n"
        "        const float m2 = simd_max(val);\n"
        "        if (simd_is_first()) {\n"
        "            if (m1 > 0.0f) {\n"
        "                atomic_fetch_max_explicit(&ctl[5u * p.nb + g0], as_type<uint>(m1),\n"
        "                                          memory_order_relaxed);\n"
        "            }\n"
        "            if (m2 > 0.0f) {\n"
        "                atomic_fetch_max_explicit(&ctl[6u * p.nb + g0], as_type<uint>(m2),\n"
        "                                          memory_order_relaxed);\n"
        "            }\n"
        "        }\n"
        "    } else {\n"
        "        if (mx > 0.0f) {\n"
        "            atomic_fetch_max_explicit(&ctl[5u * p.nb + g], as_type<uint>(mx),\n"
        "                                      memory_order_relaxed);\n"
        "        }\n"
        "        if (val > 0.0f) {\n"
        "            atomic_fetch_max_explicit(&ctl[6u * p.nb + g], as_type<uint>(val),\n"
        "                                      memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mhd_step_sum(device const uint *ctl [[buffer(0)]],\n"
        "                         device float *sum [[buffer(1)]],\n"
        "                         constant mhd_sp &p [[buffer(2)]],\n"
        "                         uint tid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (tid != 0u) return;\n"
        "    uint e = 0u;\n"
        "    float div = 0.0f;\n"
        "    for (uint g = 0u; g < p.nb; g++) {\n"
        "        e |= ctl[g];\n"
        "        const float M = as_type<float>(ctl[5u * p.nb + g]);\n"
        "        const float V = as_type<float>(ctl[6u * p.nb + g]);\n"
        "        if (M > 0.0f) div = max(div, 8.0f * (V / M));\n"
        "    }\n"
        "    sum[0] = as_type<float>(ctl[4u * p.nb]);\n"
        "    sum[1] = as_type<float>(ctl[3u * p.nb]);\n"
        "    sum[2] = div;\n"
        "    sum[3] = (e & MHD_ERR_NF) != 0u ? 1.0f\n"
        "                                    : ((e & MHD_ERR_RANGE) != 0u ? 2.0f : 0.0f);\n"
        "}\n"
        ;
}

// ---------------------------------------------------------------------------
// Per-device pipeline cache
// ---------------------------------------------------------------------------

typedef struct mhd_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLBuffer> ro_dummy;
    id<MTLComputePipelineState> zero;
    id<MTLComputePipelineState> riemann;
    id<MTLComputePipelineState> red_sum;
    id<MTLComputePipelineState> recon;
    id<MTLComputePipelineState> prim;
    id<MTLComputePipelineState> ctl;
    id<MTLComputePipelineState> flux_xe;
    id<MTLComputePipelineState> flux_ye;
    id<MTLComputePipelineState> flux_ze;
    id<MTLComputePipelineState> flux_xm;
    id<MTLComputePipelineState> flux_ym;
    id<MTLComputePipelineState> flux_zm;
    id<MTLComputePipelineState> emf_x;
    id<MTLComputePipelineState> emf_y;
    id<MTLComputePipelineState> emf_z;
    id<MTLComputePipelineState> face;
    id<MTLComputePipelineState> cell_e;
    id<MTLComputePipelineState> cell_m;
    id<MTLComputePipelineState> divb;
    id<MTLComputePipelineState> step_sum;
} mhd_gpu_cache;

static pthread_mutex_t g_mhd_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static mhd_gpu_cache *g_mhd_caches[8];
static int g_mhd_cache_count = 0;

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            char *msg, size_t msz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        if (msg != NULL && msz > 0u) {
            snprintf(msg, msz, "missing Metal mhd function '%s'",
                     name.UTF8String);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg != NULL && msz > 0u) {
        snprintf(msg, msz, "Metal mhd PSO '%s' failed: %s", name.UTF8String,
                 err != nil ? err.localizedDescription.UTF8String : "?");
    }
    return pso;
}

static void free_mhd_cache(mhd_gpu_cache *c)
{
    if (c == NULL) return;
    c->dev = nil;
    c->lib = nil;
    c->ro_dummy = nil;
    c->zero = nil;
    c->riemann = nil;
    c->red_sum = nil;
    c->recon = nil;
    c->prim = nil;
    c->ctl = nil;
    c->flux_xe = nil;
    c->flux_ye = nil;
    c->flux_ze = nil;
    c->flux_xm = nil;
    c->flux_ym = nil;
    c->flux_zm = nil;
    c->emf_x = nil;
    c->emf_y = nil;
    c->emf_z = nil;
    c->face = nil;
    c->cell_e = nil;
    c->cell_m = nil;
    c->divb = nil;
    c->step_sum = nil;
    free(c);
}

static int cache_complete(const mhd_gpu_cache *c)
{
    id<MTLComputePipelineState> const all[] = {
        c->zero,    c->riemann, c->red_sum, c->recon,   c->prim,
        c->ctl,     c->flux_xe, c->flux_ye, c->flux_ze, c->flux_xm,
        c->flux_ym, c->flux_zm, c->emf_x,   c->emf_y,   c->emf_z,
        c->face,    c->cell_e,  c->cell_m,  c->divb,    c->step_sum};
    for (size_t i = 0u; i < sizeof all / sizeof all[0]; i++) {
        if (!check_tg_fit(all[i], MHD_TG_MIN)) return 0;
    }
    return c->ro_dummy != nil;
}

static mhd_gpu_cache *get_mhd_gpu_cache(id<MTLDevice> dev, char *msg,
                                        size_t msz)
{
    pthread_mutex_lock(&g_mhd_cache_lock);
    for (int i = 0; i < g_mhd_cache_count; i++) {
        if (g_mhd_caches[i]->dev == dev) {
            mhd_gpu_cache *res = g_mhd_caches[i];
            pthread_mutex_unlock(&g_mhd_cache_lock);
            return res;
        }
    }
    pthread_mutex_unlock(&g_mhd_cache_lock);

    @autoreleasepool {
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && \
    __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if ([opts respondsToSelector:@selector(setMathMode:)]) {
            opts.mathMode = MTLMathModeSafe;
        }
#else
        opts.fastMathEnabled = NO;
#endif
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:mhd_metal_source()
                                               options:opts
                                                 error:&err];
        if (lib == nil) {
            if (msg != NULL && msz > 0u) {
                snprintf(msg, msz, "Metal mhd compile failed: %s",
                         err != nil ? err.localizedDescription.UTF8String : "?");
            }
            return NULL;
        }
        mhd_gpu_cache *c = (mhd_gpu_cache *)calloc(1u, sizeof(mhd_gpu_cache));
        if (c == NULL) {
            set_msg(msg, msz, "out of memory");
            return NULL;
        }
        c->dev = dev;
        c->lib = lib;
        c->ro_dummy = [dev newBufferWithLength:256u
                                       options:MTLResourceStorageModePrivate];
        c->zero = make_pso(dev, lib, @"mhd_zero", msg, msz);
        c->riemann = make_pso(dev, lib, @"mhd_riemann", msg, msz);
        c->red_sum = make_pso(dev, lib, @"mhd_red_sum", msg, msz);
        c->recon = make_pso(dev, lib, @"mhd_recon", msg, msz);
        c->prim = make_pso(dev, lib, @"mhd_prim", msg, msz);
        c->ctl = make_pso(dev, lib, @"mhd_ctl", msg, msz);
        c->flux_xe = make_pso(dev, lib, @"mhd_flux_x_e", msg, msz);
        c->flux_ye = make_pso(dev, lib, @"mhd_flux_y_e", msg, msz);
        c->flux_ze = make_pso(dev, lib, @"mhd_flux_z_e", msg, msz);
        c->flux_xm = make_pso(dev, lib, @"mhd_flux_x_m", msg, msz);
        c->flux_ym = make_pso(dev, lib, @"mhd_flux_y_m", msg, msz);
        c->flux_zm = make_pso(dev, lib, @"mhd_flux_z_m", msg, msz);
        c->emf_x = make_pso(dev, lib, @"mhd_emf_x", msg, msz);
        c->emf_y = make_pso(dev, lib, @"mhd_emf_y", msg, msz);
        c->emf_z = make_pso(dev, lib, @"mhd_emf_z", msg, msz);
        c->face = make_pso(dev, lib, @"mhd_face", msg, msz);
        c->cell_e = make_pso(dev, lib, @"mhd_cell_e", msg, msz);
        c->cell_m = make_pso(dev, lib, @"mhd_cell_m", msg, msz);
        c->divb = make_pso(dev, lib, @"mhd_divb", msg, msz);
        c->step_sum = make_pso(dev, lib, @"mhd_step_sum", msg, msz);
        if (!cache_complete(c)) {
            if (msg != NULL && msz > 0u && msg[0] == '\0') {
                set_msg(msg, msz, "Metal mhd pipelines unavailable");
            }
            free_mhd_cache(c);
            return NULL;
        }

        pthread_mutex_lock(&g_mhd_cache_lock);
        for (int i = 0; i < g_mhd_cache_count; i++) {
            if (g_mhd_caches[i]->dev == dev) {
                mhd_gpu_cache *ex = g_mhd_caches[i];
                pthread_mutex_unlock(&g_mhd_cache_lock);
                free_mhd_cache(c);
                return ex;
            }
        }
        if (g_mhd_cache_count < 8) {
            g_mhd_caches[g_mhd_cache_count++] = c;
        }
        pthread_mutex_unlock(&g_mhd_cache_lock);
        return c;
    }
}

// ---------------------------------------------------------------------------
// Per-slot MTLSharedEvent scratch pool (no completion handlers)
// ---------------------------------------------------------------------------

enum {
    MHD_SC_W = 0,
    MHD_SC_F0 = 1,
    MHD_SC_F1 = 2,
    MHD_SC_F2 = 3,
    MHD_SC_U1 = 4,
    MHD_SC_U2 = 5,
    MHD_SC_E0 = 6,
    MHD_SC_E1 = 7,
    MHD_SC_E2 = 8,
    MHD_SC_B1 = 9,
    MHD_SC_B2 = 10,
    MHD_SC_CTL = 11,
    MHD_SC_RED = 12,
    MHD_SC_PRIV_COUNT = 13
};

enum {
    MHD_SC_SH_STAT = 0,
    MHD_SC_SH_COUNT = 1
};

@interface BmMhdScratch : NSObject {
  @public
    id<MTLBuffer> _priv[MHD_SC_PRIV_COUNT];
    id<MTLBuffer> _sh[MHD_SC_SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmMhdScratch
- (void)dealloc
{
    for (int i = 0; i < MHD_SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < MHD_SC_SH_COUNT; i++) _sh[i] = nil;
}
@end

static int ensure_priv(BmMhdScratch *sc, id<MTLDevice> dev, int slot,
                       size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_priv[slot] == nil || sc->_priv[slot].length < need) {
        sc->_priv[slot] = nil;
        sc->_priv[slot] =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModePrivate];
    }
    return sc->_priv[slot] != nil;
}

static int ensure_sh(BmMhdScratch *sc, id<MTLDevice> dev, int slot,
                     size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_sh[slot] == nil || sc->_sh[slot].length < need) {
        sc->_sh[slot] =
            [dev newBufferWithLength:need options:MTLResourceStorageModeShared];
    }
    return sc->_sh[slot] != nil;
}

@interface BmMhdScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmMhdScratch *> *_slots;
}
- (BmMhdScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmMhdScratch *)sc;
@end

@implementation BmMhdScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [[NSMutableArray alloc] init];
    }
    return self;
}
- (void)dealloc { pthread_mutex_destroy(&_lock); }
- (BmMhdScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmMhdScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmMhdScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmMhdScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmMhdScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Handle lifecycle and adaptive BM_MHD_HETERO calibration
// ---------------------------------------------------------------------------

enum {
    MHD_OP_HLLC = 0,
    MHD_OP_HLLD = 1,
    MHD_OP_RECON = 2,
    MHD_OP_EULER = 3,
    MHD_OP_MHD = 4,
    MHD_OP_COUNT = 5
};

typedef struct mhd_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    uint32_t wake_cnt;
    uint32_t imbal_cnt;
    uint64_t last_end_ns;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double split_wall_ns;
    double cpu_wall_ns;
    double gpu_wall_ns;
    uint32_t gpu_probe;
} mhd_hetero_state;

struct bm_gpu_mhd {
    bm_mhd_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    mhd_gpu_cache *cache;
    BmMhdScratch *sync_scratch;
    BmMhdScratchPool *encode_pool;
    float user_split_frac;
    mhd_hetero_state hetero[MHD_OP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_mhd_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static mhd_gpu_cache *lazy_cache_build(bm_gpu_mhd *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    mhd_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_mhd_build_lock);
    if (c->cache == NULL) {
        mhd_gpu_cache *built = get_mhd_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    mhd_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_mhd_build_lock);
    return out;
}

static mhd_gpu_cache *lazy_cache_get(const bm_gpu_mhd *ctx_in)
{
    return lazy_cache_build((bm_gpu_mhd *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_mhd *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + MHD_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_mhd *eng,
                                        id<MTLCommandBuffer> cb,
                                        double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return BM_ERR_GPU;
        const CFTimeInterval gs = cb.GPUStartTime;
        const CFTimeInterval ge = cb.GPUEndTime;
        *gpu_ns_out += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        return BM_OK;
    }
    const uint64_t sig = ++eng->signal;
    [cb encodeSignalEvent:eng->event value:sig];
    [cb commit];
    bm_status st = wait_event_spin(eng, sig);
    if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
        return BM_ERR_GPU;
    }
    return st;
}

static bm_status summary_err_to_status(float err_code)
{
    if (err_code == 1.0f) return BM_ERR_NONFINITE;
    if (err_code == 2.0f) return BM_ERR_RANGE;
    return BM_OK;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * MHD_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else if (cur >= *slot) {
        *slot = MHD_HETERO_RATE_WEIGHT * cur +
                (1.0 - MHD_HETERO_RATE_WEIGHT) * (*slot);
    } else {
        *slot = 0.20 * cur + 0.80 * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > MHD_HETERO_OH_CAP_NS) ns = MHD_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_mhd *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    mhd_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return 0;
    if (tr->calls < 2u) return 0;
    if (tr->calls < 2u + MHD_HETERO_CAL_CALLS) return 1;
    const uint64_t now = bm_cpu_now_ns();
    if (tr->last_end_ns > 0ull && now > tr->last_end_ns + MHD_HETERO_IDLE_NS) {
        tr->wake_cnt = 4u;
        tr->recal = 0u;
        return 0;
    }
    return tr->recal != 0u ? 1 : 0;
}

// Wall-time averages fall fast and rise slowly, so one interrupted call does
// not flip the choice between CPU-only, GPU-only and split runs.
static void update_wall(double *slot, uint64_t ns)
{
    const double x = (double)ns;
    if (*slot <= 0.0) {
        *slot = x;
    } else {
        const double w = x < *slot ? 0.5 : 0.2;
        *slot = w * x + (1.0 - w) * (*slot);
    }
}

// The first call after the engine sat idle for 20 ms runs at low clocks.
static int hetero_after_idle(const bm_gpu_mhd *eng, int op)
{
    const mhd_hetero_state *tr = &eng->hetero[op];
    return tr->last_end_ns > 0ull &&
           bm_cpu_now_ns() > tr->last_end_ns + MHD_HETERO_IDLE_NS;
}

// A CPU-only call still counts, so the periodic recalibration probes the GPU
// again after a transient stall instead of pinning the shape to the CPU.
static void hetero_record_cpu_fallback(bm_gpu_mhd *eng, int op, uint64_t key,
                                       double init_frac, uint64_t wall_ns,
                                       int sample)
{
    if (eng->user_split_frac > 0.0f) return;
    mhd_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    if (sample) update_wall(&tr->cpu_wall_ns, wall_ns);
    tr->calls++;
    tr->last_end_ns = bm_cpu_now_ns();
    if ((tr->calls & 63u) == 0u) {
        tr->gpu_wall_ns = 0.0;
        tr->gpu_probe = MHD_HETERO_GPU_PROBE_CALLS;
        tr->gpu_rate = 0.0;
        tr->gpu_frac = init_frac;
        tr->recal = 1u;
    } else {
        tr->gpu_frac = 0.0;
        tr->recal = 0u;
    }
}

// A GPU-only call counts like a split; every 64th call recalibrates. The
// GPU clock lags the load the split left it, so the GPU-only wall comes from
// the last of a few back-to-back calls.
static void hetero_record_gpu_only(bm_gpu_mhd *eng, int op, uint64_t key,
                                   uint64_t wall_ns, int sample,
                                   uint64_t end_ns)
{
    if (eng->user_split_frac > 0.0f) return;
    mhd_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    if (tr->gpu_probe > 0u) {
        tr->gpu_probe--;
        if (tr->gpu_probe == 0u && sample) tr->gpu_wall_ns = (double)wall_ns;
    } else if (sample) {
        update_wall(&tr->gpu_wall_ns, wall_ns);
    }
    tr->calls++;
    tr->last_end_ns = end_ns;
    if ((tr->calls & 63u) == 0u) {
        tr->cpu_wall_ns = 0.0;
        tr->gpu_wall_ns = 0.0;
        tr->gpu_probe = MHD_HETERO_GPU_PROBE_CALLS;
        tr->recal = 1u;
    } else {
        tr->recal = 0u;
    }
}

static double hetero_choose_frac(bm_gpu_mhd *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    mhd_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = init_frac;
        tr->gpu_probe = MHD_HETERO_GPU_PROBE_CALLS;
        return init_frac;
    }
    if (tr->recal != 0u && tr->gpu_frac <= 0.0) {
        tr->gpu_frac = MHD_HETERO_MIN_FRAC;
        return MHD_HETERO_MIN_FRAC;
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        if (tr->recal != 0u && tr->gpu_frac < init_frac * 0.65 &&
            total_work / tr->cpu_rate > tr->gpu_launch_ns * 1.5) {
            return init_frac;
        }
        const double num = total_work / tr->cpu_rate - tr->gpu_launch_ns;
        const double den =
            total_work * (1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate);
        double f = (den > 0.0) ? (num / den) : init_frac;
        if (f <= 0.0) {
            if (tr->recal != 0u) return MHD_HETERO_MIN_FRAC;
            return 0.0;
        }
        // The rate model misses fixed costs: GPU launch and clock ramp-up on
        // short calls, a whole ensemble member left on the CPU. Measured
        // GPU-only calls (and one CPU-only call while splits are short) send
        // the call to whichever side alone beats the spin-waited splits. The
        // CPU share also draws power the GPU clock needs, so a split must win
        // by MHD_HETERO_SPLIT_GAIN to keep the GPU sharing the chip.
        if (tr->recal == 0u && tr->split_wall_ns > 0.0) {
            const int short_call =
                tr->split_wall_ns < (double)MHD_HETERO_CPU_CHECK_NS;
            if (tr->gpu_wall_ns <= 0.0 || tr->gpu_probe > 0u) return 1.0;
            if (short_call && tr->cpu_wall_ns <= 0.0) return 0.0;
            if (short_call && tr->cpu_wall_ns < tr->split_wall_ns &&
                tr->cpu_wall_ns <= tr->gpu_wall_ns) {
                return 0.0;
            }
            if (tr->gpu_wall_ns < tr->split_wall_ns * MHD_HETERO_SPLIT_GAIN) {
                return 1.0;
            }
        }
        if (f < MHD_HETERO_MIN_FRAC) f = MHD_HETERO_MIN_FRAC;
        if (f > MHD_HETERO_MAX_FRAC) f = MHD_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= MHD_HETERO_HYSTERESIS) {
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
        if (d > 0.0 && d < (double)MHD_HETERO_OH_CAP_NS) return (uint64_t)d;
    }
    return 20000ull;
}

// Called on every successful split call: the rates only move on calls that
// waited with GPU timestamps, but the call count and the recalibration flag
// always advance so the 64-call periodic recalibration stays alive.
static void hetero_record(bm_gpu_mhd *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns, uint64_t wall_ns,
                          uint64_t split_wall_ns, uint64_t end_ns,
                          int used_wait_ts, int probe, int after_idle)
{
    if (eng->user_split_frac > 0.0f) return;
    mhd_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    if (probe) {
        tr->split_wall_ns = 0.0;
    } else if (!used_wait_ts && !after_idle) {
        update_wall(&tr->split_wall_ns, split_wall_ns);
    }
    int need_recal = 0;
    if (used_wait_ts && gpu_ns > 0ull) {
        const double prev_gr = tr->gpu_rate;
        update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
        if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
        if (prev_gr > 0.0 && tr->gpu_rate > prev_gr * MHD_HETERO_SNAP_RATIO) {
            need_recal = 1;
        }
        tr->imbal_cnt = 0u;
    } else if (wall_ns > 0ull && cpu_ns > 0ull) {
        const uint64_t wait_ns = (wall_ns > cpu_ns) ? (wall_ns - cpu_ns) : 0ull;
        if (wait_ns * 3ull > cpu_ns && wall_ns > 150000ull &&
            tr->gpu_frac > MHD_HETERO_MIN_FRAC + 0.03) {
            tr->imbal_cnt++;
            if (tr->imbal_cnt >= 3u) {
                need_recal = 1;
                tr->imbal_cnt = 0u;
            }
        } else {
            tr->imbal_cnt = 0u;
        }
    }
    if (tr->wake_cnt > 0u) {
        tr->wake_cnt--;
        if (tr->wake_cnt == 0u) need_recal = 1;
    }
    tr->last_end_ns = end_ns;
    tr->calls++;
    if ((tr->calls & 63u) == 0u) {
        tr->cpu_wall_ns = 0.0;
        tr->gpu_wall_ns = 0.0;
        tr->gpu_probe = MHD_HETERO_GPU_PROBE_CALLS;
    }
    tr->recal = (need_recal || tr->calls == 8u || tr->calls == 16u ||
                 (tr->calls > 0u && (tr->calls & 63u) == 0u))
                    ? 1u
                    : 0u;
}

static uint32_t compute_aligned_gpu_count(uint32_t total, uint64_t align,
                                          double frac)
{
    if (align == 0ull) align = 1ull;
    if ((uint64_t)total < 2ull * align) return total;
    const uint64_t max_gpu = (((uint64_t)total - align) / align) * align;
    if (max_gpu < align) return total;
    uint64_t g = f64_to_u64_nearest((double)total * frac);
    g = ((g + align / 2ull) / align) * align;
    if (g < align) g = align;
    if (g > max_gpu) g = max_gpu;
    return (uint32_t)g;
}

static bm_mhd_mode resolve_mode(bm_gpu_mhd *eng, int any_priv, uint64_t work)
{
    if (eng->mode == BM_MHD_CPU) return BM_MHD_CPU;
    if (eng->mode == BM_MHD_GPU) return BM_MHD_GPU;
    if (eng->mode == BM_MHD_HETERO) return BM_MHD_HETERO;
    if (any_priv) return BM_MHD_GPU;
    if (work < MHD_AUTO_GPU_MIN_WORK) return BM_MHD_CPU;
    return BM_MHD_GPU;
}

bm_status bm_gpu_mhd_create(void *device, void *queue, bm_mhd_mode mode,
                            bm_gpu_mhd **out, char *message,
                            size_t message_size)
{
    if (message != NULL && message_size > 0u) message[0] = '\0';
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gpu_mhd_create arguments");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size,
                    "queue.device does not match device");
            return BM_ERR_ARG;
        }
        if (dev == nil && q != nil) dev = q.device;
        if (dev == nil) dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
        if (q == nil) q = [dev newCommandQueue];
        if (q == nil) {
            set_msg(message, message_size, "failed to create MTLCommandQueue");
            return BM_ERR_METAL;
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmMhdScratch *sync_sc = [[BmMhdScratch alloc] init];
        BmMhdScratchPool *pool = [[BmMhdScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal shared event or scratch pool");
            return BM_ERR_METAL;
        }
        bm_gpu_mhd *eng = (bm_gpu_mhd *)calloc(1u, sizeof(bm_gpu_mhd));
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        eng->mode = mode;
        eng->dev = dev;
        eng->queue = q;
        eng->event = ev;
        eng->signal = 0ull;
        eng->sync_scratch = sync_sc;
        eng->encode_pool = pool;
        eng->user_split_frac = 0.0f;
        pthread_mutex_init(&eng->lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_MHD_CPU && mode != BM_MHD_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_mhd_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_mhd_free(bm_gpu_mhd *ctx)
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

bm_status bm_gpu_mhd_set_split(bm_gpu_mhd *ctx, float gpu_frac)
{
    if (ctx == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    if (gpu_frac == 0.0f) memset(ctx->hetero, 0, sizeof ctx->hetero);
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Single-CB core encoders: every scratch buffer is allocated and every
// pipeline checked before the first compute encoder is created.
// ---------------------------------------------------------------------------

static void dispatch_1d(id<MTLComputeCommandEncoder> enc,
                        id<MTLComputePipelineState> pso, uint64_t n)
{
    NSUInteger tg = pso.maxTotalThreadsPerThreadgroup;
    if (tg > MHD_TG_MAX) tg = MHD_TG_MAX;
    tg -= tg % MHD_TG_MIN;
    if (n > (uint64_t)tg) {
        [enc dispatchThreads:MTLSizeMake((NSUInteger)n, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    } else {
        [enc dispatchThreads:MTLSizeMake((NSUInteger)n, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake((NSUInteger)n, 1u, 1u)];
    }
}

static void encode_zero_u32(id<MTLComputeCommandEncoder> enc,
                            const mhd_gpu_cache *c, id<MTLBuffer> buf,
                            uint32_t count)
{
    [enc setComputePipelineState:c->zero];
    [enc setBuffer:buf offset:0u atIndex:0u];
    [enc setBytes:&count length:sizeof count atIndex:1u];
    dispatch_1d(enc, c->zero, count);
}

static bm_status encode_riemann_core(bm_gpu_mhd *ctx, id<MTLCommandBuffer> cb,
                                     BmMhdScratch *sc, id<MTLBuffer> ul,
                                     size_t ul_off, id<MTLBuffer> ur,
                                     size_t ur_off, id<MTLBuffer> fo,
                                     size_t fo_off, id<MTLBuffer> sb,
                                     size_t sb_off,
                                     const bm_mhd_riemann_params *prm,
                                     uint32_t n)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const mhd_gpu_cache *c = lazy_cache_get(ctx);
    if (!check_tg_fit(c->zero, MHD_TG_MIN) ||
        !check_tg_fit(c->riemann, MHD_TG_MIN) ||
        !check_tg_fit(c->red_sum, MHD_TG_MIN)) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!ensure_priv(sc, ctx->dev, MHD_SC_RED, 64u)) return BM_ERR_MEMORY;
    id<MTLBuffer> red = sc->_priv[MHD_SC_RED];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    encode_zero_u32(enc, c, red, 2u);
    const gpu_mhd_rp rp = {n, (uint32_t)prm->solver, (uint32_t)prm->wave_speed,
                           prm->gamma};
    [enc setComputePipelineState:c->riemann];
    [enc setBuffer:ul offset:ul_off atIndex:0u];
    [enc setBuffer:ur offset:ur_off atIndex:1u];
    [enc setBuffer:fo offset:fo_off atIndex:2u];
    [enc setBuffer:red offset:0u atIndex:3u];
    [enc setBytes:&rp length:sizeof rp atIndex:4u];
    dispatch_1d(enc, c->riemann, n);
    if (sb != nil) {
        [enc setComputePipelineState:c->red_sum];
        [enc setBuffer:red offset:0u atIndex:0u];
        [enc setBuffer:sb offset:sb_off atIndex:1u];
        dispatch_1d(enc, c->red_sum, 1u);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_recon_core(bm_gpu_mhd *ctx, id<MTLCommandBuffer> cb,
                                   BmMhdScratch *sc, id<MTLBuffer> q,
                                   size_t q_off, id<MTLBuffer> ql,
                                   size_t ql_off, id<MTLBuffer> qr,
                                   size_t qr_off, id<MTLBuffer> sb,
                                   size_t sb_off,
                                   const bm_mhd_reconstruct_params *prm,
                                   uint32_t count)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const mhd_gpu_cache *c = lazy_cache_get(ctx);
    if (!check_tg_fit(c->zero, MHD_TG_MIN) ||
        !check_tg_fit(c->recon, MHD_TG_MIN) ||
        !check_tg_fit(c->red_sum, MHD_TG_MIN)) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!ensure_priv(sc, ctx->dev, MHD_SC_RED, 64u)) return BM_ERR_MEMORY;
    id<MTLBuffer> red = sc->_priv[MHD_SC_RED];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    encode_zero_u32(enc, c, red, 2u);
    const gpu_mhd_cp cp = {prm->nx,
                           prm->ny,
                           prm->nz,
                           prm->n_var,
                           prm->axis,
                           (uint32_t)prm->method,
                           (uint32_t)prm->bc,
                           prm->odd_var_mask,
                           count,
                           0u,
                           0u,
                           0u};
    [enc setComputePipelineState:c->recon];
    [enc setBuffer:q offset:q_off atIndex:0u];
    [enc setBuffer:ql offset:ql_off atIndex:1u];
    [enc setBuffer:qr offset:qr_off atIndex:2u];
    [enc setBuffer:red offset:0u atIndex:3u];
    [enc setBytes:&cp length:sizeof cp atIndex:4u];
    dispatch_1d(enc, c->recon, count);
    if (sb != nil) {
        [enc setComputePipelineState:c->red_sum];
        [enc setBuffer:red offset:0u atIndex:0u];
        [enc setBuffer:sb offset:sb_off atIndex:1u];
        dispatch_1d(enc, c->red_sum, 1u);
    }
    [enc endEncoding];
    return BM_OK;
}

typedef struct mhd_geom {
    uint64_t ncell, nface, nf[3], ne[3];
} mhd_geom;

static void geom_init(mhd_geom *g, const bm_mhd_grid *grid)
{
    const uint64_t x = grid->nx, y = grid->ny, z = grid->nz;
    g->ncell = x * y * z;
    g->nf[0] = (x + 1u) * y * z;
    g->nf[1] = x * (y + 1u) * z;
    g->nf[2] = x * y * (z + 1u);
    g->nface = g->nf[0] + g->nf[1] + g->nf[2];
    g->ne[0] = x * (y + 1u) * (z + 1u);
    g->ne[1] = (x + 1u) * y * (z + 1u);
    g->ne[2] = (x + 1u) * (y + 1u) * z;
}

static void fill_step_block(gpu_mhd_sp *sp, const bm_mhd_step_params *prm,
                            const mhd_geom *g, int mhd, uint32_t nb)
{
    const bm_mhd_grid *gr = &prm->grid;
    memset(sp, 0, sizeof *sp);
    sp->nx = gr->nx;
    sp->ny = gr->ny;
    sp->nz = gr->nz;
    sp->nb = nb;
    sp->ncell = (uint32_t)g->ncell;
    sp->nface = (uint32_t)g->nface;
    sp->foff1 = (uint32_t)g->nf[0];
    sp->foff2 = (uint32_t)(g->nf[0] + g->nf[1]);
    sp->nf0 = (uint32_t)g->nf[0];
    sp->nf1 = (uint32_t)g->nf[1];
    sp->nf2 = (uint32_t)g->nf[2];
    sp->mhd = mhd ? 1u : 0u;
    sp->ne0 = (uint32_t)g->ne[0];
    sp->ne1 = (uint32_t)g->ne[1];
    sp->ne2 = (uint32_t)g->ne[2];
    sp->recon = (uint32_t)prm->recon;
    sp->bcx = (int32_t)gr->bc_x;
    sp->bcy = (int32_t)gr->bc_y;
    sp->bcz = (int32_t)gr->bc_z;
    sp->ws = (int32_t)prm->wave_speed;
    sp->dx = gr->dx;
    sp->dy = gr->dy;
    sp->dz = gr->dz;
    sp->gamma = prm->gamma;
    sp->idx = 1.0f / gr->dx;
    sp->idy = 1.0f / gr->dy;
    sp->idz = 1.0f / gr->dz;
    sp->h = fminf(fminf(gr->dx, gr->dy), gr->dz);
    sp->cfl = prm->cfl > 0.0f ? prm->cfl : BM_MHD_DEFAULT_CFL;
    sp->dt_fixed = prm->dt;
}

static id<MTLComputePipelineState> flux_pso(const mhd_gpu_cache *c, int a,
                                            int mhd)
{
    if (mhd) return a == 0 ? c->flux_xm : (a == 1 ? c->flux_ym : c->flux_zm);
    return a == 0 ? c->flux_xe : (a == 1 ? c->flux_ye : c->flux_ze);
}

static id<MTLComputePipelineState> emf_pso(const mhd_gpu_cache *c, int a)
{
    return a == 0 ? c->emf_x : (a == 1 ? c->emf_y : c->emf_z);
}

// Encodes n_steps SSPRK3 steps of grids [0, nb) of the batch in one compute
// encoder. Stage s reads (src, base) and writes dst: step 0 starts from the
// input, later steps from the output, and the third stage of every step
// writes the output, which may be the input itself.
static bm_status encode_step_core(bm_gpu_mhd *ctx, id<MTLCommandBuffer> cb,
                                  BmMhdScratch *sc, id<MTLBuffer> ui,
                                  size_t ui_off, id<MTLBuffer> bi,
                                  size_t bi_off, id<MTLBuffer> uo,
                                  size_t uo_off, id<MTLBuffer> bo,
                                  size_t bo_off, id<MTLBuffer> sb,
                                  size_t sb_off,
                                  const bm_mhd_step_params *prm, int mhd,
                                  uint32_t nb, int want_div)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const mhd_gpu_cache *c = lazy_cache_get(ctx);
    id<MTLComputePipelineState> const used[] = {
        c->zero,  c->prim,   c->ctl,  flux_pso(c, 0, mhd), flux_pso(c, 1, mhd),
        flux_pso(c, 2, mhd), c->emf_x, c->emf_y, c->emf_z, c->face,
        mhd ? c->cell_m : c->cell_e,   c->divb,  c->step_sum};
    for (size_t i = 0u; i < sizeof used / sizeof used[0]; i++) {
        if (!check_tg_fit(used[i], MHD_TG_MIN)) return BM_ERR_UNSUPPORTED;
    }
    mhd_geom g;
    geom_init(&g, &prm->grid);
    const uint64_t B = nb;
    const uint64_t nw = mhd ? 8u : 5u, nfv = mhd ? 7u : 5u;
    if (!ensure_priv(sc, ctx->dev, MHD_SC_W, B * g.ncell * nw * 4u) ||
        !ensure_priv(sc, ctx->dev, MHD_SC_F0, B * g.nf[0] * nfv * 4u) ||
        !ensure_priv(sc, ctx->dev, MHD_SC_F1, B * g.nf[1] * nfv * 4u) ||
        !ensure_priv(sc, ctx->dev, MHD_SC_F2, B * g.nf[2] * nfv * 4u) ||
        !ensure_priv(sc, ctx->dev, MHD_SC_U1, B * g.ncell * 20u) ||
        !ensure_priv(sc, ctx->dev, MHD_SC_U2, B * g.ncell * 20u) ||
        !ensure_priv(sc, ctx->dev, MHD_SC_CTL, B * 7u * 4u)) {
        return BM_ERR_MEMORY;
    }
    if (mhd && (!ensure_priv(sc, ctx->dev, MHD_SC_E0, B * g.ne[0] * 4u) ||
                !ensure_priv(sc, ctx->dev, MHD_SC_E1, B * g.ne[1] * 4u) ||
                !ensure_priv(sc, ctx->dev, MHD_SC_E2, B * g.ne[2] * 4u) ||
                !ensure_priv(sc, ctx->dev, MHD_SC_B1, B * g.nface * 4u) ||
                !ensure_priv(sc, ctx->dev, MHD_SC_B2, B * g.nface * 4u))) {
        return BM_ERR_MEMORY;
    }
    id<MTLBuffer> W = sc->_priv[MHD_SC_W];
    id<MTLBuffer> F[3] = {sc->_priv[MHD_SC_F0], sc->_priv[MHD_SC_F1],
                          sc->_priv[MHD_SC_F2]};
    id<MTLBuffer> U1 = sc->_priv[MHD_SC_U1];
    id<MTLBuffer> U2 = sc->_priv[MHD_SC_U2];
    id<MTLBuffer> CT = sc->_priv[MHD_SC_CTL];
    id<MTLBuffer> dummy = c->ro_dummy;
    id<MTLBuffer> E[3] = {mhd ? sc->_priv[MHD_SC_E0] : dummy,
                          mhd ? sc->_priv[MHD_SC_E1] : dummy,
                          mhd ? sc->_priv[MHD_SC_E2] : dummy};
    id<MTLBuffer> B1 = mhd ? sc->_priv[MHD_SC_B1] : dummy;
    id<MTLBuffer> B2 = mhd ? sc->_priv[MHD_SC_B2] : dummy;

    gpu_mhd_sp sp;
    fill_step_block(&sp, prm, &g, mhd, nb);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    encode_zero_u32(enc, c, CT, (uint32_t)(B * 7u));
    const float a0s[3] = {0.0f, 0.75f, 1.0f / 3.0f};
    const float a1s[3] = {1.0f, 0.25f, 2.0f / 3.0f};
    for (uint32_t step = 0u; step < prm->n_steps; step++) {
        id<MTLBuffer> ub = step == 0u ? ui : uo;
        const size_t ub_off = step == 0u ? ui_off : uo_off;
        id<MTLBuffer> bb = mhd ? (step == 0u ? bi : bo) : dummy;
        const size_t bb_off = mhd ? (step == 0u ? bi_off : bo_off) : 0u;
        for (uint32_t s = 0u; s < 3u; s++) {
            id<MTLBuffer> us = s == 0u ? ub : (s == 1u ? U1 : U2);
            const size_t us_off = s == 0u ? ub_off : 0u;
            id<MTLBuffer> bs = s == 0u ? bb : (s == 1u ? B1 : B2);
            const size_t bs_off = s == 0u ? bb_off : 0u;
            id<MTLBuffer> ud = s == 0u ? U1 : (s == 1u ? U2 : uo);
            const size_t ud_off = s == 2u ? uo_off : 0u;
            id<MTLBuffer> bd = mhd ? (s == 0u ? B1 : (s == 1u ? B2 : bo)) : dummy;
            const size_t bd_off = (mhd && s == 2u) ? bo_off : 0u;
            sp.stage = s;
            sp.first = s == 0u ? 1u : 0u;
            sp.a0 = a0s[s];
            sp.a1 = a1s[s];
            sp.want_speed = (s == 0u && prm->dt == 0.0f) ? 1u : 0u;
            sp.check_out = (s == 2u && step + 1u == prm->n_steps) ? 1u : 0u;
            sp.is_init = (step == 0u && s == 0u) ? 1u : 0u;

            [enc setComputePipelineState:c->prim];
            [enc setBuffer:us offset:us_off atIndex:0u];
            [enc setBuffer:bs offset:bs_off atIndex:1u];
            [enc setBuffer:W offset:0u atIndex:2u];
            [enc setBuffer:CT offset:0u atIndex:3u];
            [enc setBytes:&sp length:sizeof sp atIndex:4u];
            dispatch_1d(enc, c->prim, B * g.ncell);

            [enc setComputePipelineState:c->ctl];
            [enc setBuffer:CT offset:0u atIndex:0u];
            [enc setBytes:&sp length:sizeof sp atIndex:1u];
            dispatch_1d(enc, c->ctl, B);

            for (int a = 0; a < 3; a++) {
                id<MTLComputePipelineState> fp = flux_pso(c, a, mhd);
                [enc setComputePipelineState:fp];
                [enc setBuffer:W offset:0u atIndex:0u];
                [enc setBuffer:bs offset:bs_off atIndex:1u];
                [enc setBuffer:F[a] offset:0u atIndex:2u];
                [enc setBuffer:CT offset:0u atIndex:3u];
                [enc setBytes:&sp length:sizeof sp atIndex:4u];
                dispatch_1d(enc, fp, B * g.nf[a]);
            }
            if (mhd) {
                for (int a = 0; a < 3; a++) {
                    id<MTLComputePipelineState> ep = emf_pso(c, a);
                    [enc setComputePipelineState:ep];
                    [enc setBuffer:W offset:0u atIndex:0u];
                    [enc setBuffer:F[(a + 1) % 3] offset:0u atIndex:1u];
                    [enc setBuffer:F[(a + 2) % 3] offset:0u atIndex:2u];
                    [enc setBuffer:E[a] offset:0u atIndex:3u];
                    [enc setBuffer:CT offset:0u atIndex:4u];
                    [enc setBytes:&sp length:sizeof sp atIndex:5u];
                    dispatch_1d(enc, ep, B * g.ne[a]);
                }
                [enc setComputePipelineState:c->face];
                [enc setBuffer:bs offset:bs_off atIndex:0u];
                [enc setBuffer:bb offset:bb_off atIndex:1u];
                [enc setBuffer:bd offset:bd_off atIndex:2u];
                [enc setBuffer:E[0] offset:0u atIndex:3u];
                [enc setBuffer:E[1] offset:0u atIndex:4u];
                [enc setBuffer:E[2] offset:0u atIndex:5u];
                [enc setBuffer:CT offset:0u atIndex:6u];
                [enc setBytes:&sp length:sizeof sp atIndex:7u];
                dispatch_1d(enc, c->face, B * g.nface);
            }
            id<MTLComputePipelineState> cp = mhd ? c->cell_m : c->cell_e;
            [enc setComputePipelineState:cp];
            [enc setBuffer:us offset:us_off atIndex:0u];
            [enc setBuffer:ub offset:ub_off atIndex:1u];
            [enc setBuffer:ud offset:ud_off atIndex:2u];
            [enc setBuffer:F[0] offset:0u atIndex:3u];
            [enc setBuffer:F[1] offset:0u atIndex:4u];
            [enc setBuffer:F[2] offset:0u atIndex:5u];
            [enc setBuffer:bd offset:bd_off atIndex:6u];
            [enc setBuffer:CT offset:0u atIndex:7u];
            [enc setBytes:&sp length:sizeof sp atIndex:8u];
            dispatch_1d(enc, cp, B * g.ncell);
        }
    }
    if (mhd && want_div && sb != nil) {
        [enc setComputePipelineState:c->divb];
        [enc setBuffer:bo offset:bo_off atIndex:0u];
        [enc setBuffer:CT offset:0u atIndex:1u];
        [enc setBytes:&sp length:sizeof sp atIndex:2u];
        dispatch_1d(enc, c->divb, B * g.ncell);
    }
    if (sb != nil) {
        [enc setComputePipelineState:c->step_sum];
        [enc setBuffer:CT offset:0u atIndex:0u];
        [enc setBuffer:sb offset:sb_off atIndex:1u];
        [enc setBytes:&sp length:sizeof sp atIndex:2u];
        dispatch_1d(enc, c->step_sum, 1u);
    }
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Synchronous GPU-only and split runs (caller holds ctx->lock)
// ---------------------------------------------------------------------------

typedef bm_status (^mhd_enc_fn)(id<MTLCommandBuffer> cb, uint32_t gpu_n);
typedef bm_status (^mhd_cpu_fn)(uint32_t lo, uint32_t hi);

static bm_status run_gpu_locked(bm_gpu_mhd *ctx, mhd_enc_fn enc,
                                uint32_t total, id<MTLBuffer> st_buf,
                                double *gns_out)
{
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) return BM_ERR_METAL;
    bm_status st = enc(cb, total);
    if (st != BM_OK) return st;
    st = commit_and_wait_locked(ctx, cb, gns_out);
    if (st != BM_OK) return st;
    return summary_err_to_status(((const float *)st_buf.contents)[3]);
}

// Splits [0, total) into a GPU head [0, gpu_n) and a CPU tail run alongside
// it. frac <= 0 runs everything on the CPU and frac >= 1 everything on the
// GPU (both still count the call).
static bm_status run_hetero_locked(bm_gpu_mhd *ctx, int op, uint64_t key,
                                   uint32_t total, uint64_t align,
                                   int want_info, mhd_enc_fn enc,
                                   mhd_cpu_fn cpu, id<MTLBuffer> st_buf,
                                   uint32_t *gpu_n_out, double *gns_out)
{
    *gpu_n_out = 0u;
    *gns_out = 0.0;
    const double init_frac = MHD_HETERO_INIT_FRAC;
    const int after_idle = hetero_after_idle(ctx, op);
    const double frac =
        hetero_choose_frac(ctx, op, key, (double)total, init_frac);
    if (frac <= 0.0) {
        const uint64_t t0 = bm_cpu_now_ns();
        const bm_status cst = cpu(0u, total);
        if (cst == BM_OK) {
            hetero_record_cpu_fallback(ctx, op, key, init_frac,
                                       bm_cpu_now_ns() - t0, !after_idle);
        }
        return cst;
    }
    const int gpu_only = frac >= 1.0;
    const uint32_t gpu_n =
        gpu_only ? total : compute_aligned_gpu_count(total, align, frac);
    const int cal_wait = want_hetero_cal_wait(ctx, op, key);
    const uint64_t t_e0 = bm_cpu_now_ns();
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) return BM_ERR_METAL;
    bm_status est = enc(cb, gpu_n);
    if (est != BM_OK) return est;
    const uint64_t sig = (cal_wait || want_info) ? 0ull : ++ctx->signal;
    if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
    const uint64_t t_c0 = bm_cpu_now_ns();
    [cb commit];
    const bm_status cst = gpu_n < total ? cpu(gpu_n, total) : BM_OK;
    const uint64_t t_c1 = bm_cpu_now_ns();
    bm_status wst = BM_OK;
    uint64_t gns_u = 0ull;
    if (sig == 0ull) {
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            wst = BM_ERR_GPU;
        } else if (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0.0) {
            gns_u = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
        }
    } else {
        wst = wait_event_spin(ctx, sig);
        if (wst == BM_OK && cb.status == MTLCommandBufferStatusError) {
            wst = BM_ERR_GPU;
        }
    }
    const uint64_t t_end = bm_cpu_now_ns();
    const bm_status gst =
        wst == BM_OK
            ? summary_err_to_status(((const float *)st_buf.contents)[3])
            : wst;
    const bm_status fst = merge_err(gst, cst);
    if (fst == BM_OK && gpu_only) {
        hetero_record_gpu_only(ctx, op, key, t_end - t_e0,
                               sig != 0ull && !after_idle, t_end);
    } else if (fst == BM_OK) {
        const uint64_t lns =
            (sig == 0ull && gns_u > 0ull)
                ? measure_gpu_launch_ns(cb, t_end - t_c0, gns_u, t_c1 - t_c0)
                : 0ull;
        hetero_record(ctx, op, key, (double)gpu_n, (double)(total - gpu_n),
                      gns_u, t_c1 - t_c0, lns, t_end - t_c0, t_end - t_e0,
                      t_end, sig == 0ull, cal_wait, after_idle);
    }
    *gpu_n_out = gpu_n;
    *gns_out = (double)gns_u;
    return fst;
}

// ---------------------------------------------------------------------------
// 1. Batched Riemann fluxes
// ---------------------------------------------------------------------------

bm_status bm_gpu_mhd_riemann_f32_encode(
    bm_gpu_mhd *ctx, void *cb_ptr, void *u_left_buf, size_t u_left_off,
    void *u_right_buf, size_t u_right_off, void *flux_buf, size_t flux_off,
    void *summary_buf, size_t summary_off, const bm_mhd_riemann_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status pst = bm_mhd_riemann_params_check(params);
    if (pst != BM_OK) return pst;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> ul = (__bridge id<MTLBuffer>)u_left_buf;
        id<MTLBuffer> ur = (__bridge id<MTLBuffer>)u_right_buf;
        id<MTLBuffer> fo = (__bridge id<MTLBuffer>)flux_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;
        const size_t bytes =
            (size_t)params->n * bm_mhd_solver_nvars(params->solver) * 4u;
        if (!check_range(ul, u_left_off, bytes, 4u) ||
            !check_range(ur, u_right_off, bytes, 4u) ||
            !check_range(fo, flux_off, bytes, 4u) ||
            (sb != nil && !check_range(sb, summary_off, 16u, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[2] = {fo, sb};
        const size_t o_off[2] = {flux_off, summary_off};
        const size_t o_len[2] = {bytes, sb != nil ? 16u : 0u};
        id<MTLBuffer> ins[2] = {ul, ur};
        const size_t i_off[2] = {u_left_off, u_right_off};
        const size_t i_len[2] = {bytes, bytes};
        if (check_m_x_n_overlaps(outs, o_off, o_len, 2, ins, i_off, i_len, 2) !=
            BM_OK) {
            return BM_ERR_ARG;
        }
        BmMhdScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        bm_status st = encode_riemann_core(ctx, cb, sc, ul, u_left_off, ur,
                                           u_right_off, fo, flux_off, sb,
                                           summary_off, params, params->n);
        if (st == BM_OK) {
            sc.doneSig++;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_mhd_riemann_f32(bm_gpu_mhd *ctx, void *u_left_buf,
                                 void *u_right_buf, void *flux_buf,
                                 const bm_mhd_riemann_params *params,
                                 bm_mhd_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status pst = bm_mhd_riemann_params_check(params);
    if (pst != BM_OK) return pst;
    @autoreleasepool {
        id<MTLBuffer> ul = (__bridge id<MTLBuffer>)u_left_buf;
        id<MTLBuffer> ur = (__bridge id<MTLBuffer>)u_right_buf;
        id<MTLBuffer> fo = (__bridge id<MTLBuffer>)flux_buf;
        const uint32_t nv = bm_mhd_solver_nvars(params->solver);
        const uint32_t n = params->n;
        const size_t bytes = (size_t)n * nv * 4u;
        if (!check_range(ul, 0u, bytes, 4u) || !check_range(ur, 0u, bytes, 4u) ||
            !check_range(fo, 0u, bytes, 4u)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[1] = {fo};
        const size_t o_off[1] = {0u};
        const size_t o_len[1] = {bytes};
        id<MTLBuffer> ins[2] = {ul, ur};
        const size_t i_off[2] = {0u, 0u};
        const size_t i_len[2] = {bytes, bytes};
        if (check_m_x_n_overlaps(outs, o_off, o_len, 1, ins, i_off, i_len, 2) !=
            BM_OK) {
            return BM_ERR_ARG;
        }
        const int any_priv =
            is_private_buf(ul) || is_private_buf(ur) || is_private_buf(fo);
        if ((ctx->mode == BM_MHD_CPU || ctx->mode == BM_MHD_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const bm_mhd_mode eff = resolve_mode(ctx, any_priv, n);
        if (eff == BM_MHD_CPU) {
            return bm_cpu_mhd_riemann_f32((const float *)ul.contents,
                                          (const float *)ur.contents,
                                          (float *)fo.contents, params, info);
        }
        pthread_mutex_lock(&ctx->lock);
        BmMhdScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, MHD_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> stb = sc->_sh[MHD_SC_SH_STAT];
        mhd_enc_fn enc = ^bm_status(id<MTLCommandBuffer> cb, uint32_t gn) {
          return encode_riemann_core(ctx, cb, sc, ul, 0u, ur, 0u, fo, 0u, stb,
                                     0u, params, gn);
        };
        __block float cpu_s = 0.0f;
        uint32_t gpu_n = n;
        double gns = 0.0;
        bm_status st;
        if (eff == BM_MHD_GPU) {
            st = run_gpu_locked(ctx, enc, n, stb, info != NULL ? &gns : NULL);
        } else {
            const float *pl = (const float *)ul.contents;
            const float *pr = (const float *)ur.contents;
            float *pf = (float *)fo.contents;
            mhd_cpu_fn cpu = ^bm_status(uint32_t lo, uint32_t hi) {
              return bm_cpu_mhd_riemann_range(pl, pr, pf, params, lo, hi,
                                              &cpu_s);
            };
            const uint64_t kv[4] = {n, (uint64_t)params->solver,
                                    (uint64_t)params->wave_speed,
                                    params->threads};
            const int op =
                params->solver == BM_MHD_HLLD ? MHD_OP_HLLD : MHD_OP_HLLC;
            st = run_hetero_locked(ctx, op, shape_key_mhd(kv, 4), n,
                                   cacheline_step_u64((uint64_t)nv * 4u),
                                   info != NULL, enc, cpu, stb, &gpu_n, &gns);
        }
        const float gpu_s =
            (st == BM_OK && gpu_n > 0u) ? ((const float *)stb.contents)[0] : 0.0f;
        pthread_mutex_unlock(&ctx->lock);
        if (st == BM_OK && info != NULL) {
            const double ms = fmax((double)gpu_s, (double)cpu_s);
            if (!isfinite(ms) || !isfinite(gns)) return BM_ERR_NONFINITE;
            memset(info, 0, sizeof *info);
            info->gpu_items = gpu_n;
            info->cpu_items = n - gpu_n;
            info->max_speed = ms;
            info->gpu_ns = gns;
        }
        return st;
    }
}

// ---------------------------------------------------------------------------
// 2. Interface reconstruction
// ---------------------------------------------------------------------------

bm_status bm_gpu_mhd_reconstruct_f32_encode(
    bm_gpu_mhd *ctx, void *cb_ptr, void *q_buf, size_t q_off,
    void *q_left_buf, size_t q_left_off, void *q_right_buf, size_t q_right_off,
    void *summary_buf, size_t summary_off,
    const bm_mhd_reconstruct_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status pst = bm_mhd_reconstruct_params_check(params);
    if (pst != BM_OK) return pst;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> q = (__bridge id<MTLBuffer>)q_buf;
        id<MTLBuffer> ql = (__bridge id<MTLBuffer>)q_left_buf;
        id<MTLBuffer> qr = (__bridge id<MTLBuffer>)q_right_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;
        const uint64_t nf = bm_mhd_recon_face_count(params);
        const size_t qb = (size_t)params->nx * params->ny * params->nz *
                          params->n_var * 4u;
        const size_t fb = (size_t)nf * params->n_var * 4u;
        if (!check_range(q, q_off, qb, 4u) ||
            !check_range(ql, q_left_off, fb, 4u) ||
            !check_range(qr, q_right_off, fb, 4u) ||
            (sb != nil && !check_range(sb, summary_off, 16u, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[3] = {ql, qr, sb};
        const size_t o_off[3] = {q_left_off, q_right_off, summary_off};
        const size_t o_len[3] = {fb, fb, sb != nil ? 16u : 0u};
        id<MTLBuffer> ins[1] = {q};
        const size_t i_off[1] = {q_off};
        const size_t i_len[1] = {qb};
        if (check_m_x_n_overlaps(outs, o_off, o_len, 3, ins, i_off, i_len, 1) !=
            BM_OK) {
            return BM_ERR_ARG;
        }
        BmMhdScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        bm_status st =
            encode_recon_core(ctx, cb, sc, q, q_off, ql, q_left_off, qr,
                              q_right_off, sb, summary_off, params, (uint32_t)nf);
        if (st == BM_OK) {
            sc.doneSig++;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_mhd_reconstruct_f32(bm_gpu_mhd *ctx, void *q_buf,
                                     void *q_left_buf, void *q_right_buf,
                                     const bm_mhd_reconstruct_params *params,
                                     bm_mhd_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status pst = bm_mhd_reconstruct_params_check(params);
    if (pst != BM_OK) return pst;
    @autoreleasepool {
        id<MTLBuffer> q = (__bridge id<MTLBuffer>)q_buf;
        id<MTLBuffer> ql = (__bridge id<MTLBuffer>)q_left_buf;
        id<MTLBuffer> qr = (__bridge id<MTLBuffer>)q_right_buf;
        const uint32_t nf = (uint32_t)bm_mhd_recon_face_count(params);
        const size_t qb = (size_t)params->nx * params->ny * params->nz *
                          params->n_var * 4u;
        const size_t fb = (size_t)nf * params->n_var * 4u;
        if (!check_range(q, 0u, qb, 4u) || !check_range(ql, 0u, fb, 4u) ||
            !check_range(qr, 0u, fb, 4u)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[2] = {ql, qr};
        const size_t o_off[2] = {0u, 0u};
        const size_t o_len[2] = {fb, fb};
        id<MTLBuffer> ins[1] = {q};
        const size_t i_off[1] = {0u};
        const size_t i_len[1] = {qb};
        if (check_m_x_n_overlaps(outs, o_off, o_len, 2, ins, i_off, i_len, 1) !=
            BM_OK) {
            return BM_ERR_ARG;
        }
        const int any_priv =
            is_private_buf(q) || is_private_buf(ql) || is_private_buf(qr);
        if ((ctx->mode == BM_MHD_CPU || ctx->mode == BM_MHD_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const bm_mhd_mode eff =
            resolve_mode(ctx, any_priv, (uint64_t)nf * params->n_var);
        if (eff == BM_MHD_CPU) {
            return bm_cpu_mhd_reconstruct_f32((const float *)q.contents,
                                              (float *)ql.contents,
                                              (float *)qr.contents, params,
                                              info);
        }
        pthread_mutex_lock(&ctx->lock);
        BmMhdScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, MHD_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> stb = sc->_sh[MHD_SC_SH_STAT];
        mhd_enc_fn enc = ^bm_status(id<MTLCommandBuffer> cb, uint32_t gn) {
          return encode_recon_core(ctx, cb, sc, q, 0u, ql, 0u, qr, 0u, stb, 0u,
                                   params, gn);
        };
        uint32_t gpu_n = nf;
        double gns = 0.0;
        bm_status st;
        if (eff == BM_MHD_GPU) {
            st = run_gpu_locked(ctx, enc, nf, stb, info != NULL ? &gns : NULL);
        } else {
            const float *pq = (const float *)q.contents;
            float *pl = (float *)ql.contents;
            float *pr = (float *)qr.contents;
            mhd_cpu_fn cpu = ^bm_status(uint32_t lo, uint32_t hi) {
              return bm_cpu_mhd_reconstruct_range(pq, pl, pr, params, lo, hi);
            };
            const uint64_t kv[9] = {params->nx,
                                    params->ny,
                                    params->nz,
                                    params->n_var,
                                    params->axis,
                                    (uint64_t)params->method,
                                    (uint64_t)params->bc,
                                    params->odd_var_mask,
                                    params->threads};
            st = run_hetero_locked(
                ctx, MHD_OP_RECON, shape_key_mhd(kv, 9), nf,
                cacheline_step_u64((uint64_t)params->n_var * 4u), info != NULL,
                enc, cpu, stb, &gpu_n, &gns);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st == BM_OK && info != NULL) {
            if (!isfinite(gns)) return BM_ERR_NONFINITE;
            memset(info, 0, sizeof *info);
            info->gpu_items = gpu_n;
            info->cpu_items = nf - gpu_n;
            info->gpu_ns = gns;
        }
        return st;
    }
}

// ---------------------------------------------------------------------------
// 3. and 4. Multi-step Euler and ideal MHD steppers
// ---------------------------------------------------------------------------

typedef struct step_bufs {
    id<MTLBuffer> ui, bi, uo, bo;
    size_t ui_off, bi_off, uo_off, bo_off;
    size_t u_len, b_len;
} step_bufs;

// Outputs may coincide exactly with their own input; any other overlap
// between an output and an input, between the two outputs or with the
// summary is an argument error.
static int step_overlap_ok(const step_bufs *s, id<MTLBuffer> sb, size_t sb_off,
                           int mhd)
{
    const int u_alias = s->uo == s->ui && s->uo_off == s->ui_off;
    const int b_alias = mhd && s->bo == s->bi && s->bo_off == s->bi_off;
    if (!u_alias &&
        bufs_overlap(s->uo, s->uo_off, s->u_len, s->ui, s->ui_off, s->u_len)) {
        return 0;
    }
    if (mhd) {
        if (!b_alias && bufs_overlap(s->bo, s->bo_off, s->b_len, s->bi,
                                     s->bi_off, s->b_len)) {
            return 0;
        }
        if (bufs_overlap(s->uo, s->uo_off, s->u_len, s->bi, s->bi_off,
                         s->b_len) ||
            bufs_overlap(s->bo, s->bo_off, s->b_len, s->ui, s->ui_off,
                         s->u_len) ||
            bufs_overlap(s->uo, s->uo_off, s->u_len, s->bo, s->bo_off,
                         s->b_len)) {
            return 0;
        }
    }
    if (sb != nil) {
        if (bufs_overlap(sb, sb_off, 16u, s->ui, s->ui_off, s->u_len) ||
            bufs_overlap(sb, sb_off, 16u, s->uo, s->uo_off, s->u_len)) {
            return 0;
        }
        if (mhd && (bufs_overlap(sb, sb_off, 16u, s->bi, s->bi_off, s->b_len) ||
                    bufs_overlap(sb, sb_off, 16u, s->bo, s->bo_off, s->b_len))) {
            return 0;
        }
    }
    return 1;
}

static int step_bufs_init(step_bufs *s, const bm_mhd_step_params *prm,
                          int mhd)
{
    mhd_geom g;
    geom_init(&g, &prm->grid);
    s->u_len = (size_t)(g.ncell * prm->grid.n_batch * 20u);
    s->b_len = mhd ? (size_t)(g.nface * prm->grid.n_batch * 4u) : 0u;
    if (!check_range(s->ui, s->ui_off, s->u_len, 4u) ||
        !check_range(s->uo, s->uo_off, s->u_len, 4u)) {
        return 0;
    }
    if (mhd && (!check_range(s->bi, s->bi_off, s->b_len, 4u) ||
                !check_range(s->bo, s->bo_off, s->b_len, 4u))) {
        return 0;
    }
    return 1;
}

static bm_status step_encode(bm_gpu_mhd *ctx, void *cb_ptr, void *u_in_buf,
                             size_t u_in_off, void *b_in_buf, size_t b_in_off,
                             void *u_out_buf, size_t u_out_off,
                             void *b_out_buf, size_t b_out_off,
                             void *summary_buf, size_t summary_off,
                             const bm_mhd_step_params *params, int mhd)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status pst = bm_mhd_step_params_check(params, mhd);
    if (pst != BM_OK) return pst;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        step_bufs s;
        s.ui = (__bridge id<MTLBuffer>)u_in_buf;
        s.uo = (__bridge id<MTLBuffer>)u_out_buf;
        s.bi = mhd ? (__bridge id<MTLBuffer>)b_in_buf : nil;
        s.bo = mhd ? (__bridge id<MTLBuffer>)b_out_buf : nil;
        s.ui_off = u_in_off;
        s.uo_off = u_out_off;
        s.bi_off = mhd ? b_in_off : 0u;
        s.bo_off = mhd ? b_out_off : 0u;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;
        if (!step_bufs_init(&s, params, mhd) ||
            (sb != nil && !check_range(sb, summary_off, 16u, 4u)) ||
            !step_overlap_ok(&s, sb, summary_off, mhd)) {
            return BM_ERR_ARG;
        }
        BmMhdScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        bm_status st = encode_step_core(
            ctx, cb, sc, s.ui, s.ui_off, s.bi, s.bi_off, s.uo, s.uo_off, s.bo,
            s.bo_off, sb, summary_off, params, mhd, params->grid.n_batch, 1);
        if (st == BM_OK) {
            sc.doneSig++;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_mhd_euler_step_f32_encode(bm_gpu_mhd *ctx, void *cb,
                                           void *u_in_buf, size_t u_in_off,
                                           void *u_out_buf, size_t u_out_off,
                                           void *summary_buf,
                                           size_t summary_off,
                                           const bm_mhd_step_params *params)
{
    return step_encode(ctx, cb, u_in_buf, u_in_off, NULL, 0u, u_out_buf,
                       u_out_off, NULL, 0u, summary_buf, summary_off, params,
                       0);
}

bm_status bm_gpu_mhd_step_f32_encode(bm_gpu_mhd *ctx, void *cb,
                                     void *u_in_buf, size_t u_in_off,
                                     void *b_in_buf, size_t b_in_off,
                                     void *u_out_buf, size_t u_out_off,
                                     void *b_out_buf, size_t b_out_off,
                                     void *summary_buf, size_t summary_off,
                                     const bm_mhd_step_params *params)
{
    return step_encode(ctx, cb, u_in_buf, u_in_off, b_in_buf, b_in_off,
                       u_out_buf, u_out_off, b_out_buf, b_out_off, summary_buf,
                       summary_off, params, 1);
}

static bm_status step_sync(bm_gpu_mhd *ctx, void *u_in_buf, void *b_in_buf,
                           void *u_out_buf, void *b_out_buf,
                           const bm_mhd_step_params *params, int mhd,
                           bm_mhd_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status pst = bm_mhd_step_params_check(params, mhd);
    if (pst != BM_OK) return pst;
    @autoreleasepool {
        step_bufs s;
        s.ui = (__bridge id<MTLBuffer>)u_in_buf;
        s.uo = (__bridge id<MTLBuffer>)u_out_buf;
        s.bi = mhd ? (__bridge id<MTLBuffer>)b_in_buf : nil;
        s.bo = mhd ? (__bridge id<MTLBuffer>)b_out_buf : nil;
        s.ui_off = 0u;
        s.uo_off = 0u;
        s.bi_off = 0u;
        s.bo_off = 0u;
        if (!step_bufs_init(&s, params, mhd) ||
            !step_overlap_ok(&s, nil, 0u, mhd)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(s.ui) || is_private_buf(s.uo) ||
                             is_private_buf(s.bi) || is_private_buf(s.bo);
        if ((ctx->mode == BM_MHD_CPU || ctx->mode == BM_MHD_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const bm_mhd_grid *gr = &params->grid;
        const uint64_t cells = (uint64_t)gr->nx * gr->ny * gr->nz;
        const uint32_t nb = gr->n_batch;
        const bm_mhd_mode eff =
            resolve_mode(ctx, any_priv, cells * nb * params->n_steps);
        if (eff == BM_MHD_CPU) {
            if (mhd) {
                return bm_cpu_mhd_step_f32(
                    (const float *)s.ui.contents, (const float *)s.bi.contents,
                    (float *)s.uo.contents, (float *)s.bo.contents, params,
                    info);
            }
            return bm_cpu_mhd_euler_step_f32((const float *)s.ui.contents,
                                             (float *)s.uo.contents, params,
                                             info);
        }
        pthread_mutex_lock(&ctx->lock);
        BmMhdScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, MHD_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> stb = sc->_sh[MHD_SC_SH_STAT];
        const int want_div = info != NULL && mhd;
        mhd_enc_fn enc = ^bm_status(id<MTLCommandBuffer> cb, uint32_t gn) {
          return encode_step_core(ctx, cb, sc, s.ui, 0u, s.bi, 0u, s.uo, 0u,
                                  s.bo, 0u, stb, 0u, params, mhd, gn,
                                  want_div);
        };
        uint32_t gpu_n = nb;
        double gns = 0.0;
        __block double ct = 0.0, cdt = 0.0, cdiv = 0.0;
        bm_status st;
        if (eff == BM_MHD_GPU || nb == 1u) {
            st = run_gpu_locked(ctx, enc, nb, stb, info != NULL ? &gns : NULL);
        } else {
            const float *pui = (const float *)s.ui.contents;
            const float *pbi = mhd ? (const float *)s.bi.contents : NULL;
            float *puo = (float *)s.uo.contents;
            float *pbo = mhd ? (float *)s.bo.contents : NULL;
            mhd_cpu_fn cpu = ^bm_status(uint32_t lo, uint32_t hi) {
              return bm_cpu_mhd_steps_range(pui, pbi, puo, pbo, params, mhd, lo,
                                            hi, want_div, &ct, &cdt, &cdiv);
            };
            mhd_geom g;
            geom_init(&g, gr);
            uint64_t align = cacheline_step_u64(g.ncell * 20u);
            if (mhd) {
                const uint64_t ab = cacheline_step_u64(g.nface * 4u);
                align = align / gcd_u64(align, ab) * ab;
            }
            const uint64_t kv[13] = {gr->nx,
                                     gr->ny,
                                     gr->nz,
                                     nb,
                                     params->n_steps,
                                     (uint64_t)params->recon,
                                     (uint64_t)params->wave_speed,
                                     (uint64_t)gr->bc_x,
                                     (uint64_t)gr->bc_y,
                                     (uint64_t)gr->bc_z,
                                     params->dt > 0.0f ? 1u : 0u,
                                     params->threads,
                                     (uint64_t)mhd};
            st = run_hetero_locked(ctx, mhd ? MHD_OP_MHD : MHD_OP_EULER,
                                   shape_key_mhd(kv, 13), nb, align,
                                   info != NULL, enc, cpu, stb, &gpu_n, &gns);
        }
        float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (st == BM_OK && gpu_n > 0u) {
            memcpy(sum, stb.contents, sizeof sum);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (st == BM_OK && info != NULL) {
            const double t = gpu_n > 0u ? (double)sum[0] : ct;
            const double dt = gpu_n > 0u ? (double)sum[1] : cdt;
            const double div = fmax(gpu_n > 0u ? (double)sum[2] : 0.0, cdiv);
            if (!isfinite(t) || !isfinite(dt) || !isfinite(div) ||
                !isfinite(gns)) {
                return BM_ERR_NONFINITE;
            }
            memset(info, 0, sizeof *info);
            info->gpu_items = gpu_n;
            info->cpu_items = nb - gpu_n;
            info->steps = params->n_steps;
            info->t_elapsed = t;
            info->dt_last = dt;
            info->div_b = div;
            info->gpu_ns = gns;
        }
        return st;
    }
}

bm_status bm_gpu_mhd_euler_step_f32(bm_gpu_mhd *ctx, void *u_in_buf,
                                    void *u_out_buf,
                                    const bm_mhd_step_params *params,
                                    bm_mhd_info *info)
{
    return step_sync(ctx, u_in_buf, NULL, u_out_buf, NULL, params, 0, info);
}

bm_status bm_gpu_mhd_step_f32(bm_gpu_mhd *ctx, void *u_in_buf, void *b_in_buf,
                              void *u_out_buf, void *b_out_buf,
                              const bm_mhd_step_params *params,
                              bm_mhd_info *info)
{
    return step_sync(ctx, u_in_buf, b_in_buf, u_out_buf, b_out_buf, params, 1,
                     info);
}
