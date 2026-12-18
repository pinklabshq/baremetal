// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <dispatch/dispatch.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/chem.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define CVS_CPU_THREADS 10u
#define CVS_TRIAL_SAMPLES 3
#define CVS_TRIAL_WARM_NS 15000000ull
#define CVS_SPIN_TIMEOUT_NS 60000000000ull
#define CVS_MAX_CANDS 8
#define CVS_MAX_RAM_BYTES (6ull << 30)
#define CVS_PI 3.14159265358979323846264338327950288
#define CVS_TWO_PI_5_2 34.98683665524972569331048322974
#define CVS_INV_SQRT3 0.577350269189625764509148780502
#define CVS_VFORCE_CHUNK 256u
#define CVS_DFT_CHUNK 4096u
#define CVS_MPSG_DFT_CHUNK 16384u
#define CVS_MPSG_ERI_CHUNK 16384u
#define CVS_MPSG_1E_CHUNK 64u
#define CVS_MAX_QUARTETS 16777216u
#define CVS_MAX_GRID 4194304u

typedef enum cvs_kind {
    CVS_HETERO_ONE_ELECTRON = 0,
    CVS_HETERO_ERI_QUARTETS = 1,
    CVS_HETERO_FOCK_BUILD = 2,
    CVS_GPU_FOCK_BUILD = 3,
    CVS_GPU_RHF_SCF = 4,
    CVS_HETERO_DFT_XC = 5,
} cvs_kind;

typedef enum cvs_cand {
    CC_GCD_10C = 0,
    CC_VFORCE_10C = 1,
    CC_CBLAS_VFORCE_10C = 2,
    CC_CBLAS_GCD_10C = 3,
    CC_LAPACK_10C = 4,
    CC_LAPACK_VFORCE_10C = 5,
    CC_MPS_LAPACK = 6,
    CC_MPSG_L1 = 7,
    CC_MPSG_L0 = 8,
    CC_MPSG_EX_L1 = 9,
    CC_MPSG_EX_L0 = 10,
} cvs_cand;

static id<MTLDevice> g_cvs_dev;
static id<MTLCommandQueue> g_cvs_q;
static id<MTLSharedEvent> g_cvs_ev;
static uint64_t g_cvs_sig;

static bm_status cvs_open_metal(char *message, size_t message_size)
{
    if (g_cvs_dev != nil) return BM_OK;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        snprintf(message, message_size, "this machine has no Metal device");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (q == nil || ev == nil) {
        snprintf(message, message_size,
                 "Metal refused command queue or shared event");
        return BM_ERR_METAL;
    }
    g_cvs_dev = dev;
    g_cvs_q = q;
    g_cvs_ev = ev;
    return BM_OK;
}

static inline int cvs_is_mpsg(cvs_cand c)
{
    return c >= CC_MPSG_L1 && c <= CC_MPSG_EX_L0;
}

static inline uint64_t cvs_sm64(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double cvs_u01(uint64_t *st)
{
    return (double)(cvs_sm64(st) >> 11) * 0x1.0p-53;
}

static int cvs_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double cvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> cvs_alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_cvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static bm_status cvs_wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_cvs_sig;
    [mcb encodeSignalEvent:g_cvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_cvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > CVS_SPIN_TIMEOUT_NS) {
            [mcb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// ---------------------------------------------------------------------------
// Standard STO-3G Basis Constants & Realistic 3D Water Cluster Builder
// ---------------------------------------------------------------------------

static const uint8_t k_cvs_lx[3][6] = {
    {0, 0, 0, 0, 0, 0},
    {1, 0, 0, 0, 0, 0},
    {2, 1, 1, 0, 0, 0},
};
static const uint8_t k_cvs_ly[3][6] = {
    {0, 0, 0, 0, 0, 0},
    {0, 1, 0, 0, 0, 0},
    {0, 1, 0, 2, 1, 0},
};
static const uint8_t k_cvs_lz[3][6] = {
    {0, 0, 0, 0, 0, 0},
    {0, 0, 1, 0, 0, 0},
    {0, 0, 1, 0, 1, 2},
};
static const double k_cvs_cnorm[3][6] = {
    {1.0, 1.0, 1.0, 1.0, 1.0, 1.0},
    {1.0, 1.0, 1.0, 1.0, 1.0, 1.0},
    {CVS_INV_SQRT3, 1.0, 1.0, CVS_INV_SQRT3, 1.0, CVS_INV_SQRT3},
};

static const float k_sto3g_h1s_a[3] = {3.42525091f, 0.62391373f, 0.16885540f};
static const float k_sto3g_h1s_c[3] = {0.15432897f, 0.53532814f, 0.44463454f};
static const float k_sto3g_he1s_a[3] = {6.36242139f, 1.15892300f, 0.31364979f};
static const float k_sto3g_he1s_c[3] = {0.15432897f, 0.53532814f, 0.44463454f};
static const float k_sto3g_o1s_a[3] = {130.7093200f, 23.8088610f, 6.4436083f};
static const float k_sto3g_o1s_c[3] = {0.15432897f, 0.53532814f, 0.44463454f};
static const float k_sto3g_o2s_a[3] = {5.0331513f, 1.1695961f, 0.3803890f};
static const float k_sto3g_o2s_c[3] = {-0.09996723f, 0.39951283f, 0.70011547f};
static const float k_sto3g_o2p_a[3] = {5.0331513f, 1.1695961f, 0.3803890f};
static const float k_sto3g_o2p_c[3] = {0.15591627f, 0.60768372f, 0.39195739f};

typedef struct cvs_mol {
    bm_chem_basis_desc basis;
    uint32_t n_electrons;
    float *atoms;
    float *sgeom;
    uint32_t *smeta;
    float *prims;
    uint32_t *bf_sh;
    uint8_t *bf_cart;
} cvs_mol;

static void cvs_mol_free(cvs_mol *m)
{
    if (!m) return;
    free(m->atoms);
    free(m->sgeom);
    free(m->smeta);
    free(m->prims);
    free(m->bf_sh);
    free(m->bf_cart);
    memset(m, 0, sizeof *m);
}

static int cvs_make_water_cluster(uint32_t target_nbf, cvs_mol *m)
{
    memset(m, 0, sizeof *m);
    if (target_nbf == 0u || target_nbf > BM_CHEM_MAX_BF) return 0;

    const uint32_t n_wat = target_nbf / 7u;
    const uint32_t rem = target_nbf % 7u;
    const uint32_t n_h2 = rem / 2u;
    const uint32_t n_he = rem % 2u;

    const uint32_t n_atoms = n_wat * 3u + n_h2 * 2u + n_he;
    const uint32_t n_shells = n_wat * 5u + n_h2 * 2u + n_he;
    const uint32_t n_prims = n_shells * 3u;
    const uint32_t n_elec = n_wat * 10u + n_h2 * 2u + n_he * 2u;

    m->atoms = (float *)calloc((size_t)n_atoms * 4u, sizeof(float));
    m->sgeom = (float *)calloc((size_t)n_shells * 4u, sizeof(float));
    m->smeta = (uint32_t *)calloc((size_t)n_shells * 4u, sizeof(uint32_t));
    m->prims = (float *)calloc((size_t)n_prims * 2u, sizeof(float));
    m->bf_sh = (uint32_t *)calloc(target_nbf, sizeof(uint32_t));
    m->bf_cart = (uint8_t *)calloc(target_nbf, sizeof(uint8_t));
    if (!m->atoms || !m->sgeom || !m->smeta || !m->prims || !m->bf_sh ||
        !m->bf_cart) {
        cvs_mol_free(m);
        return 0;
    }

    const uint32_t n_sites = n_wat + n_h2 + n_he;
    uint32_t side = (uint32_t)ceil(cbrt((double)n_sites));
    if (side < 1u) side = 1u;
    const float sp = 5.2f; // ~2.75 Angstrom liquid water O-O spacing

    uint32_t ia = 0u, site = 0u;
    __block uint32_t is = 0u;
    __block uint32_t ip = 0u;
    __block uint32_t ibf = 0u;

    // Helper block to append one contracted shell
    void (^add_sh)(float, float, float, uint32_t, const float *, const float *) =
        ^(float x, float y, float z, uint32_t L, const float *a, const float *c) {
            m->sgeom[4u * is + 0u] = x;
            m->sgeom[4u * is + 1u] = y;
            m->sgeom[4u * is + 2u] = z;
            m->sgeom[4u * is + 3u] = 0.0f;
            m->smeta[4u * is + 0u] = L;
            m->smeta[4u * is + 1u] = ip;
            m->smeta[4u * is + 2u] = 3u;
            m->smeta[4u * is + 3u] = ibf;
            float eff[3];
            bm_chem_shell_normalize_f32(L, 3u, a, c, eff);
            for (uint32_t k = 0u; k < 3u; k++) {
                m->prims[2u * ip + 0u] = a[k];
                m->prims[2u * ip + 1u] = eff[k];
                ip++;
            }
            const uint32_t nc = bm_chem_shell_ncart(L);
            for (uint32_t k = 0u; k < nc; k++) {
                m->bf_sh[ibf] = is;
                m->bf_cart[ibf] = (uint8_t)k;
                ibf++;
            }
            is++;
        };

    for (uint32_t w = 0u; w < n_wat; w++, site++) {
        uint32_t gx = site % side;
        uint32_t gy = (site / side) % side;
        uint32_t gz = site / (side * side);
        float ox = (float)gx * sp + ((gy & 1u) ? 0.45f : 0.0f);
        float oy = (float)gy * sp + ((gz & 1u) ? 0.35f : 0.0f);
        float oz = (float)gz * sp;
        // Slight deterministic orientation variation per water molecule
        float ang = (float)(w % 6u) * 0.35f;
        float ca = cosf(ang), sa = sinf(ang);
        float hx1 = ox + ca * 1.4304f;
        float hy1 = oy + sa * 1.4304f;
        float hz1 = oz + 1.1072f;
        float hx2 = ox - ca * 1.4304f;
        float hy2 = oy - sa * 1.4304f;
        float hz2 = oz + 1.1072f;

        m->atoms[4u * ia + 0u] = ox;
        m->atoms[4u * ia + 1u] = oy;
        m->atoms[4u * ia + 2u] = oz;
        m->atoms[4u * ia + 3u] = 8.0f;
        ia++;
        m->atoms[4u * ia + 0u] = hx1;
        m->atoms[4u * ia + 1u] = hy1;
        m->atoms[4u * ia + 2u] = hz1;
        m->atoms[4u * ia + 3u] = 1.0f;
        ia++;
        m->atoms[4u * ia + 0u] = hx2;
        m->atoms[4u * ia + 1u] = hy2;
        m->atoms[4u * ia + 2u] = hz2;
        m->atoms[4u * ia + 3u] = 1.0f;
        ia++;

        add_sh(ox, oy, oz, 0u, k_sto3g_o1s_a, k_sto3g_o1s_c);
        add_sh(ox, oy, oz, 0u, k_sto3g_o2s_a, k_sto3g_o2s_c);
        add_sh(ox, oy, oz, 1u, k_sto3g_o2p_a, k_sto3g_o2p_c);
        add_sh(hx1, hy1, hz1, 0u, k_sto3g_h1s_a, k_sto3g_h1s_c);
        add_sh(hx2, hy2, hz2, 0u, k_sto3g_h1s_a, k_sto3g_h1s_c);
    }

    for (uint32_t h = 0u; h < n_h2; h++, site++) {
        uint32_t gx = site % side;
        uint32_t gy = (site / side) % side;
        uint32_t gz = site / (side * side);
        float cx = (float)gx * sp;
        float cy = (float)gy * sp;
        float cz = (float)gz * sp;
        m->atoms[4u * ia + 0u] = cx - 0.70f;
        m->atoms[4u * ia + 1u] = cy;
        m->atoms[4u * ia + 2u] = cz;
        m->atoms[4u * ia + 3u] = 1.0f;
        ia++;
        m->atoms[4u * ia + 0u] = cx + 0.70f;
        m->atoms[4u * ia + 1u] = cy;
        m->atoms[4u * ia + 2u] = cz;
        m->atoms[4u * ia + 3u] = 1.0f;
        ia++;
        add_sh(cx - 0.70f, cy, cz, 0u, k_sto3g_h1s_a, k_sto3g_h1s_c);
        add_sh(cx + 0.70f, cy, cz, 0u, k_sto3g_h1s_a, k_sto3g_h1s_c);
    }

    if (n_he > 0u) {
        uint32_t gx = site % side;
        uint32_t gy = (site / side) % side;
        uint32_t gz = site / (side * side);
        float cx = (float)gx * sp;
        float cy = (float)gy * sp;
        float cz = (float)gz * sp;
        m->atoms[4u * ia + 0u] = cx;
        m->atoms[4u * ia + 1u] = cy;
        m->atoms[4u * ia + 2u] = cz;
        m->atoms[4u * ia + 3u] = 2.0f;
        ia++;
        add_sh(cx, cy, cz, 0u, k_sto3g_he1s_a, k_sto3g_he1s_c);
    }

    m->basis.n_atoms = n_atoms;
    m->basis.n_shells = n_shells;
    m->basis.n_bf = ibf;
    m->basis.n_prims = ip;
    m->n_electrons = n_elec;
    return (ibf == target_nbf && ia == n_atoms && is == n_shells &&
            ip == n_prims);
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Reference Quantum Chemistry Implementations
// ---------------------------------------------------------------------------

static inline void cvs_boys_f64(uint32_t mmax, double T, double *out)
{
    if (T < 1.0e-14) {
        for (uint32_t m = 0u; m <= mmax; m++) out[m] = 1.0 / (double)(2u * m + 1u);
        return;
    }
    if (T < 36.0) {
        double term = 1.0 / (double)(2u * mmax + 1u);
        double sum = term;
        for (uint32_t k = 1u; k <= 80u; k++) {
            term *= (2.0 * T) / (double)(2u * mmax + 2u * k + 1u);
            sum += term;
            if (term <= 1.0e-16 * sum) break;
        }
        double emt = exp(-T);
        out[mmax] = emt * sum;
        for (int m = (int)mmax - 1; m >= 0; m--) {
            out[m] = (2.0 * T * out[m + 1] + emt) / (double)(2 * m + 1);
        }
    } else {
        double inv_2t = 0.5 / T;
        double f = 0.5 * sqrt(CVS_PI / T);
        out[0] = f;
        for (uint32_t m = 1u; m <= mmax; m++) {
            f *= (double)(2u * m - 1u) * inv_2t;
            out[m] = f;
        }
    }
}

static inline void cvs_hermite_e1d_f64(uint32_t la, uint32_t lb, double pa,
                                       double pb, double inv_2g,
                                       double E[3][3][5])
{
    for (uint32_t i = 0u; i <= la; i++)
        for (uint32_t j = 0u; j <= lb; j++)
            for (uint32_t t = 0u; t <= la + lb; t++) E[i][j][t] = 0.0;
    E[0][0][0] = 1.0;
    for (uint32_t i = 1u; i <= la; i++) {
        for (uint32_t t = 0u; t <= i; t++) {
            double v = pa * E[i - 1u][0][t];
            if (t > 0u) v += inv_2g * E[i - 1u][0][t - 1u];
            if (t + 1u <= i - 1u) v += (double)(t + 1u) * E[i - 1u][0][t + 1u];
            E[i][0][t] = v;
        }
    }
    for (uint32_t j = 1u; j <= lb; j++) {
        for (uint32_t i = 0u; i <= la; i++) {
            for (uint32_t t = 0u; t <= i + j; t++) {
                double v = pb * E[i][j - 1u][t];
                if (t > 0u) v += inv_2g * E[i][j - 1u][t - 1u];
                if (t + 1u <= i + j - 1u)
                    v += (double)(t + 1u) * E[i][j - 1u][t + 1u];
                E[i][j][t] = v;
            }
        }
    }
}

static inline void cvs_axis_contract_f64(uint32_t l_ax, uint32_t rem,
                                         double d_ax, const double *W,
                                         const double *in_r, double *out_r)
{
    double prev[9], cur[9];
    const uint32_t mmax = l_ax + rem;
    for (uint32_t n = 0u; n <= rem; n++) out_r[n] = W[0] * in_r[n];
    if (l_ax == 0u) return;
    for (uint32_t n = 0u; n <= mmax; n++) prev[n] = in_r[n];
    for (uint32_t n = 0u; n + 1u <= mmax; n++) cur[n] = d_ax * in_r[n + 1u];
    for (uint32_t n = 0u; n <= rem; n++) out_r[n] += W[1] * cur[n];
    for (uint32_t k = 2u; k <= l_ax; k++) {
        double nxt[9];
        const uint32_t lim = mmax - k;
        const double km1 = (double)(k - 1u);
        for (uint32_t n = 0u; n <= lim; n++) {
            nxt[n] = d_ax * cur[n + 1u] + km1 * prev[n + 1u];
        }
        for (uint32_t n = 0u; n <= rem; n++) out_r[n] += W[k] * nxt[n];
        for (uint32_t n = 0u; n <= lim + 1u; n++) prev[n] = cur[n];
        for (uint32_t n = 0u; n <= lim; n++) cur[n] = nxt[n];
    }
}

static inline double cvs_ov1d_f64(uint32_t la, uint32_t lb, double pa,
                                  double pb, double inv_2g)
{
    double ov[3][5];
    ov[0][0] = 1.0;
    for (uint32_t i = 1u; i <= la; i++) {
        double v = pa * ov[i - 1u][0];
        if (i > 1u) v += inv_2g * (double)(i - 1u) * ov[i - 2u][0];
        ov[i][0] = v;
    }
    for (uint32_t j = 1u; j <= lb; j++) {
        for (uint32_t i = 0u; i <= la; i++) {
            double v = pb * ov[i][j - 1u];
            if (i > 0u) v += inv_2g * (double)i * ov[i - 1u][j - 1u];
            if (j > 1u) v += inv_2g * (double)(j - 1u) * ov[i][j - 2u];
            ov[i][j] = v;
        }
    }
    return ov[la][lb];
}

static void cvs_ref_one_electron_f64(const cvs_mol *m, double *S, double *T,
                                     double *V)
{
    const uint32_t n = m->basis.n_bf;
    const uint32_t ns = m->basis.n_shells;
    const uint32_t na = m->basis.n_atoms;
    dispatch_apply(
        CVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t tid) {
            for (uint32_t sa = (uint32_t)tid; sa < ns; sa += CVS_CPU_THREADS) {
                const uint32_t la = m->smeta[4u * sa + 0u];
                const uint32_t pa0 = m->smeta[4u * sa + 1u];
                const uint32_t npa = m->smeta[4u * sa + 2u];
                const uint32_t bfa0 = m->smeta[4u * sa + 3u];
                const uint32_t nca = bm_chem_shell_ncart(la);
                const double ax = (double)m->sgeom[4u * sa + 0u];
                const double ay = (double)m->sgeom[4u * sa + 1u];
                const double az = (double)m->sgeom[4u * sa + 2u];
                for (uint32_t sb = sa; sb < ns; sb++) {
                    const uint32_t lb = m->smeta[4u * sb + 0u];
                    const uint32_t pb0 = m->smeta[4u * sb + 1u];
                    const uint32_t npb = m->smeta[4u * sb + 2u];
                    const uint32_t bfb0 = m->smeta[4u * sb + 3u];
                    const uint32_t ncb = bm_chem_shell_ncart(lb);
                    const double bx = (double)m->sgeom[4u * sb + 0u];
                    const double by = (double)m->sgeom[4u * sb + 1u];
                    const double bz = (double)m->sgeom[4u * sb + 2u];
                    const double ab2 = (ax - bx) * (ax - bx) +
                                       (ay - by) * (ay - by) +
                                       (az - bz) * (az - bz);
                    double sloc[36] = {0}, tloc[36] = {0}, vloc[36] = {0};
                    for (uint32_t ip = 0u; ip < npa; ip++) {
                        const double alpha = (double)m->prims[2u * (pa0 + ip)];
                        const double ca =
                            (double)m->prims[2u * (pa0 + ip) + 1u];
                        for (uint32_t jp = 0u; jp < npb; jp++) {
                            const double beta =
                                (double)m->prims[2u * (pb0 + jp)];
                            const double cb =
                                (double)m->prims[2u * (pb0 + jp) + 1u];
                            const double g = alpha + beta;
                            const double inv_g = 1.0 / g;
                            const double inv_2g = 0.5 * inv_g;
                            const double kab = exp(-(alpha * beta * inv_g) * ab2);
                            const double cc = ca * cb * kab;
                            const double px = (alpha * ax + beta * bx) * inv_g;
                            const double py = (alpha * ay + beta * by) * inv_g;
                            const double pz = (alpha * az + beta * bz) * inv_g;
                            const double pax = px - ax, pay = py - ay,
                                         paz = pz - az;
                            const double pbx = px - bx, pby = py - by,
                                         pbz = pz - bz;
                            const double pi_g = sqrt(CVS_PI * inv_g);
                            const double s_pref = cc * pi_g * pi_g * pi_g;
                            const double v_pref = cc * (2.0 * CVS_PI * inv_g);

                            double Ex[3][3][5], Ey[3][3][5], Ez[3][3][5];
                            cvs_hermite_e1d_f64(la, lb, pax, pbx, inv_2g, Ex);
                            cvs_hermite_e1d_f64(la, lb, pay, pby, inv_2g, Ey);
                            cvs_hermite_e1d_f64(la, lb, paz, pbz, inv_2g, Ez);

                            for (uint32_t ci = 0u; ci < nca; ci++) {
                                const uint32_t lxa = k_cvs_lx[la][ci];
                                const uint32_t lya = k_cvs_ly[la][ci];
                                const uint32_t lza = k_cvs_lz[la][ci];
                                for (uint32_t cj = 0u; cj < ncb; cj++) {
                                    const uint32_t lxb = k_cvs_lx[lb][cj];
                                    const uint32_t lyb = k_cvs_ly[lb][cj];
                                    const uint32_t lzb = k_cvs_lz[lb][cj];
                                    const double sx = Ex[lxa][lxb][0];
                                    const double sy = Ey[lya][lyb][0];
                                    const double sz = Ez[lza][lzb][0];
                                    const uint32_t idx = ci * ncb + cj;
                                    sloc[idx] += s_pref * sx * sy * sz;

                                    // Exact 1D kinetic terms
                                    double tx =
                                        beta * (double)(2u * lxb + 1u) * sx -
                                        2.0 * beta * beta *
                                            cvs_ov1d_f64(lxa, lxb + 2u, pax,
                                                         pbx, inv_2g);
                                    if (lxb >= 2u) {
                                        tx -= 0.5 *
                                              (double)(lxb * (lxb - 1u)) *
                                              Ex[lxa][lxb - 2u][0];
                                    }
                                    double ty =
                                        beta * (double)(2u * lyb + 1u) * sy -
                                        2.0 * beta * beta *
                                            cvs_ov1d_f64(lya, lyb + 2u, pay,
                                                         pby, inv_2g);
                                    if (lyb >= 2u) {
                                        ty -= 0.5 *
                                              (double)(lyb * (lyb - 1u)) *
                                              Ey[lya][lyb - 2u][0];
                                    }
                                    double tz =
                                        beta * (double)(2u * lzb + 1u) * sz -
                                        2.0 * beta * beta *
                                            cvs_ov1d_f64(lza, lzb + 2u, paz,
                                                         pbz, inv_2g);
                                    if (lzb >= 2u) {
                                        tz -= 0.5 *
                                              (double)(lzb * (lzb - 1u)) *
                                              Ez[lza][lzb - 2u][0];
                                    }
                                    tloc[idx] += s_pref * (tx * sy * sz +
                                                           sx * ty * sz +
                                                           sx * sy * tz);
                                }
                            }

                            // Nuclear attraction over all atoms
                            const uint32_t ltot_max = la + lb;
                            for (uint32_t a = 0u; a < na; a++) {
                                const double za = (double)m->atoms[4u * a + 3u];
                                if (za == 0.0) continue;
                                const double pcx =
                                    px - (double)m->atoms[4u * a + 0u];
                                const double pcy =
                                    py - (double)m->atoms[4u * a + 1u];
                                const double pcz =
                                    pz - (double)m->atoms[4u * a + 2u];
                                const double tval =
                                    g * (pcx * pcx + pcy * pcy + pcz * pcz);
                                double Fv[9], r0[9];
                                cvs_boys_f64(ltot_max, tval, Fv);
                                double pw = 1.0, m2g = -2.0 * g;
                                for (uint32_t mm = 0u; mm <= ltot_max; mm++) {
                                    r0[mm] = pw * Fv[mm];
                                    pw *= m2g;
                                }
                                const double vp = -za * v_pref;
                                for (uint32_t ci = 0u; ci < nca; ci++) {
                                    const uint32_t lxa = k_cvs_lx[la][ci];
                                    const uint32_t lya = k_cvs_ly[la][ci];
                                    const uint32_t lza = k_cvs_lz[la][ci];
                                    for (uint32_t cj = 0u; cj < ncb; cj++) {
                                        const uint32_t lxb = k_cvs_lx[lb][cj];
                                        const uint32_t lyb = k_cvs_ly[lb][cj];
                                        const uint32_t lzb = k_cvs_lz[lb][cj];
                                        double b1[9], b2[9], b3[1];
                                        cvs_axis_contract_f64(
                                            lxa + lxb,
                                            lya + lyb + lza + lzb, pcx,
                                            Ex[lxa][lxb], r0, b1);
                                        cvs_axis_contract_f64(
                                            lya + lyb, lza + lzb, pcy,
                                            Ey[lya][lyb], b1, b2);
                                        cvs_axis_contract_f64(
                                            lza + lzb, 0u, pcz, Ez[lza][lzb],
                                            b2, b3);
                                        vloc[ci * ncb + cj] += vp * b3[0];
                                    }
                                }
                            }
                        }
                    }
                    for (uint32_t ci = 0u; ci < nca; ci++) {
                        const uint32_t mu = bfa0 + ci;
                        const double na_c = k_cvs_cnorm[la][ci];
                        for (uint32_t cj = 0u; cj < ncb; cj++) {
                            const uint32_t nu = bfb0 + cj;
                            if (sa == sb && nu < mu) continue;
                            const double nc = na_c * k_cvs_cnorm[lb][cj];
                            const uint32_t idx = ci * ncb + cj;
                            const double sv = sloc[idx] * nc;
                            const double tv = tloc[idx] * nc;
                            const double vv = vloc[idx] * nc;
                            S[(size_t)mu * n + nu] = sv;
                            T[(size_t)mu * n + nu] = tv;
                            V[(size_t)mu * n + nu] = vv;
                            if (nu != mu) {
                                S[(size_t)nu * n + mu] = sv;
                                T[(size_t)nu * n + mu] = tv;
                                V[(size_t)nu * n + mu] = vv;
                            }
                        }
                    }
                }
            }
        });
}

// Precomputed double-precision basis-pair primitives for fast exact ERI / Fock ref
typedef struct cvs_pprim_d {
    double g, px, py, pz, cck;
    double Ex[5], Ey[5], Ez[5];
} cvs_pprim_d;

typedef struct cvs_bfpair_d {
    uint32_t a, b;
    uint32_t lx, ly, lz, np;
    double ncart;
    double q_bound;
    cvs_pprim_d pp[9]; // 3 x 3 primitives for STO-3G
} cvs_bfpair_d;

static inline double cvs_eval_pair_eri_f64(const cvs_bfpair_d *pa,
                                           const cvs_bfpair_d *pb)
{
    const uint32_t tx = pa->lx + pb->lx;
    const uint32_t ty = pa->ly + pb->ly;
    const uint32_t tz = pa->lz + pb->lz;
    const uint32_t ltot = tx + ty + tz;
    double acc = 0.0;
    for (uint32_t i = 0u; i < pa->np; i++) {
        const cvs_pprim_d *bi = &pa->pp[i];
        for (uint32_t j = 0u; j < pb->np; j++) {
            const cvs_pprim_d *kj = &pb->pp[j];
            const double gsum = bi->g + kj->g;
            const double rho = (bi->g * kj->g) / gsum;
            const double pqx = bi->px - kj->px;
            const double pqy = bi->py - kj->py;
            const double pqz = bi->pz - kj->pz;
            const double tval = rho * (pqx * pqx + pqy * pqy + pqz * pqz);
            const double pref =
                (CVS_TWO_PI_5_2 / (bi->g * kj->g * sqrt(gsum))) *
                (bi->cck * kj->cck);
            if (ltot == 0u) {
                double f0;
                cvs_boys_f64(0u, tval, &f0);
                acc += pref * f0;
            } else {
                double Fv[9], r0[9];
                cvs_boys_f64(ltot, tval, Fv);
                double pw = 1.0, m2r = -2.0 * rho;
                for (uint32_t mm = 0u; mm <= ltot; mm++) {
                    r0[mm] = pw * Fv[mm];
                    pw *= m2r;
                }
                double Wx[9] = {0}, Wy[9] = {0}, Wz[9] = {0};
                for (uint32_t t = 0u; t <= pa->lx; t++)
                    for (uint32_t u = 0u; u <= pb->lx; u++)
                        Wx[t + u] +=
                            bi->Ex[t] * ((u & 1u) ? -1.0 : 1.0) * kj->Ex[u];
                for (uint32_t t = 0u; t <= pa->ly; t++)
                    for (uint32_t u = 0u; u <= pb->ly; u++)
                        Wy[t + u] +=
                            bi->Ey[t] * ((u & 1u) ? -1.0 : 1.0) * kj->Ey[u];
                for (uint32_t t = 0u; t <= pa->lz; t++)
                    for (uint32_t u = 0u; u <= pb->lz; u++)
                        Wz[t + u] +=
                            bi->Ez[t] * ((u & 1u) ? -1.0 : 1.0) * kj->Ez[u];
                double b1[9], b2[9], b3[1];
                cvs_axis_contract_f64(tx, ty + tz, pqx, Wx, r0, b1);
                cvs_axis_contract_f64(ty, tz, pqy, Wy, b1, b2);
                cvs_axis_contract_f64(tz, 0u, pqz, Wz, b2, b3);
                acc += pref * b3[0];
            }
        }
    }
    return acc * (pa->ncart * pb->ncart);
}

static void cvs_build_bfpair_d(const cvs_mol *m, uint32_t a, uint32_t b,
                               cvs_bfpair_d *out)
{
    const uint32_t sa = m->bf_sh[a], sb = m->bf_sh[b];
    const uint32_t ca = m->bf_cart[a], cb = m->bf_cart[b];
    const uint32_t la = m->smeta[4u * sa + 0u], lb = m->smeta[4u * sb + 0u];
    const uint32_t pa0 = m->smeta[4u * sa + 1u], pb0 = m->smeta[4u * sb + 1u];
    const uint32_t npa = m->smeta[4u * sa + 2u], npb = m->smeta[4u * sb + 2u];
    const uint32_t lxa = k_cvs_lx[la][ca], lya = k_cvs_ly[la][ca],
                   lza = k_cvs_lz[la][ca];
    const uint32_t lxb = k_cvs_lx[lb][cb], lyb = k_cvs_ly[lb][cb],
                   lzb = k_cvs_lz[lb][cb];
    out->a = a;
    out->b = b;
    out->lx = lxa + lxb;
    out->ly = lya + lyb;
    out->lz = lza + lzb;
    out->ncart = k_cvs_cnorm[la][ca] * k_cvs_cnorm[lb][cb];

    const double ax = (double)m->sgeom[4u * sa + 0u];
    const double ay = (double)m->sgeom[4u * sa + 1u];
    const double az = (double)m->sgeom[4u * sa + 2u];
    const double bx = (double)m->sgeom[4u * sb + 0u];
    const double by = (double)m->sgeom[4u * sb + 1u];
    const double bz = (double)m->sgeom[4u * sb + 2u];
    const double ab2 = (ax - bx) * (ax - bx) + (ay - by) * (ay - by) +
                       (az - bz) * (az - bz);
    uint32_t cnt = 0u;
    for (uint32_t ip = 0u; ip < npa; ip++) {
        const double alpha = (double)m->prims[2u * (pa0 + ip)];
        const double ca_p = (double)m->prims[2u * (pa0 + ip) + 1u];
        for (uint32_t jp = 0u; jp < npb; jp++) {
            const double beta = (double)m->prims[2u * (pb0 + jp)];
            const double cb_p = (double)m->prims[2u * (pb0 + jp) + 1u];
            const double g = alpha + beta;
            const double inv_g = 1.0 / g;
            const double mr2 = (alpha * beta * inv_g) * ab2;
            if (mr2 > 28.0) continue;
            const double cck = ca_p * cb_p * exp(-mr2);
            if (fabs(cck) == 0.0) continue;
            cvs_pprim_d *d = &out->pp[cnt++];
            d->g = g;
            d->px = (alpha * ax + beta * bx) * inv_g;
            d->py = (alpha * ay + beta * by) * inv_g;
            d->pz = (alpha * az + beta * bz) * inv_g;
            d->cck = cck;
            double E[3][3][5];
            cvs_hermite_e1d_f64(lxa, lxb, d->px - ax, d->px - bx, 0.5 * inv_g,
                                E);
            for (uint32_t t = 0u; t <= out->lx; t++) d->Ex[t] = E[lxa][lxb][t];
            cvs_hermite_e1d_f64(lya, lyb, d->py - ay, d->py - by, 0.5 * inv_g,
                                E);
            for (uint32_t t = 0u; t <= out->ly; t++) d->Ey[t] = E[lya][lyb][t];
            cvs_hermite_e1d_f64(lza, lzb, d->pz - az, d->pz - bz, 0.5 * inv_g,
                                E);
            for (uint32_t t = 0u; t <= out->lz; t++) d->Ez[t] = E[lza][lzb][t];
        }
    }
    out->np = cnt;
    double diag = cvs_eval_pair_eri_f64(out, out);
    out->q_bound = diag > 0.0 ? sqrt(diag) : 0.0;
}

static int cvs_ref_eri_f64(const cvs_mol *m, const uint32_t *quartets,
                           uint32_t nq, double *out)
{
    const uint32_t n = m->basis.n_bf;
    const uint32_t n_up = (n * (n + 1u)) / 2u;
    cvs_bfpair_d *pairs = (cvs_bfpair_d *)calloc(n_up, sizeof(cvs_bfpair_d));
    uint32_t *pmap = (uint32_t *)malloc((size_t)n * n * sizeof(uint32_t));
    if (!pairs || !pmap) {
        free(pairs);
        free(pmap);
        return 0;
    }
    uint32_t idx = 0u;
    for (uint32_t a = 0u; a < n; a++) {
        for (uint32_t b = a; b < n; b++) {
            cvs_build_bfpair_d(m, a, b, &pairs[idx]);
            pmap[(size_t)a * n + b] = idx;
            pmap[(size_t)b * n + a] = idx;
            idx++;
        }
    }
    dispatch_apply(
        CVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t tid) {
            const uint32_t lo = (uint32_t)(((uint64_t)nq * tid) / CVS_CPU_THREADS);
            const uint32_t hi =
                (uint32_t)(((uint64_t)nq * (tid + 1u)) / CVS_CPU_THREADS);
            for (uint32_t q = lo; q < hi; q++) {
                uint32_t a = quartets[4u * q + 0u];
                uint32_t b = quartets[4u * q + 1u];
                uint32_t c = quartets[4u * q + 2u];
                uint32_t d = quartets[4u * q + 3u];
                const cvs_bfpair_d *pab = &pairs[pmap[(size_t)a * n + b]];
                const cvs_bfpair_d *pcd = &pairs[pmap[(size_t)c * n + d]];
                out[q] = cvs_eval_pair_eri_f64(pab, pcd);
            }
        });
    free(pairs);
    free(pmap);
    return 1;
}

static int cvs_ref_fock_f64(const cvs_mol *m, const float *P, double stol,
                            double *J_out, double *K_out)
{
    const uint32_t n = m->basis.n_bf;
    const uint32_t n_up = (n * (n + 1u)) / 2u;
    cvs_bfpair_d *all_p = (cvs_bfpair_d *)calloc(n_up, sizeof(cvs_bfpair_d));
    uint32_t *sym_map = (uint32_t *)malloc((size_t)n * n * sizeof(uint32_t));
    uint32_t *sym_list = (uint32_t *)malloc(n_up * sizeof(uint32_t));
    double *p_sym = (double *)malloc(n_up * sizeof(double));
    uint32_t *roff = (uint32_t *)calloc((size_t)n + 1u, sizeof(uint32_t));
    if (!all_p || !sym_map || !sym_list || !p_sym || !roff) {
        free(all_p); free(sym_map); free(sym_list); free(p_sym); free(roff);
        return 0;
    }
    dispatch_apply(
        CVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t tid) {
            for (uint32_t a = (uint32_t)tid; a < n; a += CVS_CPU_THREADS) {
                uint32_t base = a * n - (a * (a - 1u)) / 2u;
                for (uint32_t b = a; b < n; b++) {
                    cvs_build_bfpair_d(m, a, b, &all_p[base + (b - a)]);
                }
            }
        });
    double qmax = 0.0;
    for (uint32_t i = 0u; i < n_up; i++) {
        if (all_p[i].q_bound > qmax) qmax = all_p[i].q_bound;
    }
    const double pcut = (qmax > 0.0 && stol > 0.0) ? (stol / qmax) : 0.0;
    uint32_t n_sym = 0u;
    for (size_t i = 0u; i < (size_t)n * n; i++) sym_map[i] = UINT32_MAX;
    for (uint32_t i = 0u; i < n_up; i++) {
        if (all_p[i].q_bound >= pcut && all_p[i].q_bound > 0.0) {
            uint32_t a = all_p[i].a, b = all_p[i].b;
            sym_map[(size_t)a * n + b] = i;
            sym_map[(size_t)b * n + a] = i;
            sym_list[n_sym] = i;
            p_sym[n_sym] = (a == b)
                               ? (double)P[(size_t)a * n + b]
                               : ((double)P[(size_t)a * n + b] +
                                  (double)P[(size_t)b * n + a]);
            n_sym++;
            roff[a + 1u]++;
            if (b != a) roff[b + 1u]++;
        }
    }
    for (uint32_t i = 0u; i < n; i++) roff[i + 1u] += roff[i];
    const uint32_t tot_adj = roff[n];
    uint32_t *rnbr = (uint32_t *)malloc((tot_adj > 0u ? tot_adj : 1u) * sizeof(uint32_t));
    uint32_t *rpidx = (uint32_t *)malloc((tot_adj > 0u ? tot_adj : 1u) * sizeof(uint32_t));
    uint32_t *rcur = (uint32_t *)malloc(n * sizeof(uint32_t));
    if (!rnbr || !rpidx || !rcur) {
        free(all_p); free(sym_map); free(sym_list); free(p_sym); free(roff);
        free(rnbr); free(rpidx); free(rcur);
        return 0;
    }
    memcpy(rcur, roff, n * sizeof(uint32_t));
    for (uint32_t k = 0u; k < n_sym; k++) {
        uint32_t i = sym_list[k];
        uint32_t a = all_p[i].a, b = all_p[i].b;
        uint32_t p1 = rcur[a]++;
        rnbr[p1] = b;
        rpidx[p1] = i;
        if (b != a) {
            uint32_t p2 = rcur[b]++;
            rnbr[p2] = a;
            rpidx[p2] = i;
        }
    }

    dispatch_apply(
        CVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t tid) {
            for (uint32_t mu = (uint32_t)tid; mu < n; mu += CVS_CPU_THREADS) {
                for (uint32_t nu = mu; nu < n; nu++) {
                    double jv = 0.0, kv = 0.0;
                    uint32_t bi = sym_map[(size_t)mu * n + nu];
                    if (bi != UINT32_MAX) {
                        const cvs_bfpair_d *pab = &all_p[bi];
                        for (uint32_t ki = 0u; ki < n_sym; ki++) {
                            double pv = p_sym[ki];
                            if (pv == 0.0) continue;
                            const cvs_bfpair_d *pcd = &all_p[sym_list[ki]];
                            double qp = pab->q_bound * pcd->q_bound;
                            if (stol > 0.0 && (qp < stol || qp * fabs(pv) < stol))
                                continue;
                            jv += pv * cvs_eval_pair_eri_f64(pab, pcd);
                        }
                    }
                    uint32_t rb_m = roff[mu], re_m = roff[mu + 1u];
                    uint32_t rb_n = roff[nu], re_n = roff[nu + 1u];
                    for (uint32_t ia = rb_m; ia < re_m; ia++) {
                        const cvs_bfpair_d *pml = &all_p[rpidx[ia]];
                        uint32_t lam = rnbr[ia];
                        for (uint32_t ib = rb_n; ib < re_n; ib++) {
                            double pv = (double)P[(size_t)lam * n + rnbr[ib]];
                            if (pv == 0.0) continue;
                            const cvs_bfpair_d *pns = &all_p[rpidx[ib]];
                            double qp = pml->q_bound * pns->q_bound;
                            if (stol > 0.0 && (qp < stol || qp * fabs(pv) < stol))
                                continue;
                            kv += pv * cvs_eval_pair_eri_f64(pml, pns);
                        }
                    }
                    J_out[(size_t)mu * n + nu] = jv;
                    K_out[(size_t)mu * n + nu] = kv;
                    if (nu != mu) {
                        J_out[(size_t)nu * n + mu] = jv;
                        K_out[(size_t)nu * n + mu] = kv;
                    }
                }
            }
        });

    free(all_p); free(sym_map); free(sym_list); free(p_sym); free(roff);
    free(rnbr); free(rpidx); free(rcur);
    return 1;
}

static inline void cvs_pbe_f64(double rho, double gamma, double *ex_out,
                               double *vr_out, double *vg_out)
{
    const double rho13 = pow(rho, 1.0 / 3.0);
    const double cx = -0.73855876638202240588;
    const double ex_lda = cx * rho13;
    const double vx_lda = (4.0 / 3.0) * ex_lda;

    // PW92 LDA correlation (exact Perdew-Burke-Ernzerhof 1996 PBE)
    const double Ac = 0.0310907, a1 = 0.21370;
    const double b1 = 7.5957, b2 = 3.5876, b3 = 1.6382, b4 = 0.49294;
    const double rs = pow(3.0 / (4.0 * CVS_PI), 1.0 / 3.0) / rho13;
    const double sqrs = sqrt(rs);
    const double Q0 = -2.0 * Ac * (1.0 + a1 * rs);
    const double Q1 =
        2.0 * Ac * (b1 * sqrs + b2 * rs + b3 * rs * sqrs + b4 * rs * rs);
    const double dQ1 =
        Ac * (b1 / sqrs + 2.0 * b2 + 3.0 * b3 * sqrs + 4.0 * b4 * rs);
    const double lp = log(1.0 + 1.0 / Q1);
    const double ec_lda = Q0 * lp;
    const double dec_drs = -2.0 * Ac * a1 * lp - (Q0 * dQ1) / (Q1 * (Q1 + 1.0));
    const double vc_lda = ec_lda - (rs / 3.0) * dec_drs;

    // PBE exchange enhancement
    const double kf = pow(3.0 * CVS_PI * CVS_PI, 1.0 / 3.0) * rho13;
    const double g_cl = gamma > 0.0 ? gamma : 0.0;
    const double denom_s = 2.0 * kf * rho;
    const double s2 = g_cl / (denom_s * denom_s);
    const double kappa = 0.804, mu = 0.2195149727645171;
    const double uk = 1.0 + (mu / kappa) * s2;
    const double Fx = 1.0 + kappa - kappa / uk;
    const double dFx_ds2 = mu / (uk * uk);
    const double ex_pbe = ex_lda * Fx;
    const double vx_r = vx_lda * Fx - (8.0 / 3.0) * ex_lda * dFx_ds2 * s2;
    const double vx_g = rho * ex_lda * dFx_ds2 / (denom_s * denom_s);

    // PBE correlation enhancement
    const double ks = sqrt(4.0 * kf / CVS_PI);
    const double denom_t = 2.0 * ks * rho;
    const double t2_p = g_cl / (denom_t * denom_t);
    const double beta = 0.06672455060314922;
    const double gam_p = 0.031090690869654895;
    const double bg = beta / gam_p;
    const double u_ec = -ec_lda / gam_p;
    double H = 0.0, dH_dec = 0.0, dH_dt2 = 0.0;
    if (u_ec > 50.0) {
        const double QH = 1.0 + bg * t2_p;
        H = gam_p * log(QH);
        dH_dt2 = beta / QH;
    } else if (u_ec > 1.0e-14) {
        const double em1 = expm1(u_ec);
        const double A_p = bg / em1;
        const double y = A_p * t2_p;
        const double D = 1.0 + y + y * y;
        const double gg = (1.0 + y) / D;
        const double QH = 1.0 + bg * t2_p * gg;
        H = gam_p * log(QH);
        const double inv_D2 = 1.0 / (D * D);
        dH_dt2 = (beta / QH) * ((1.0 + 2.0 * y) * inv_D2);
        const double dH_dA = (beta / QH) * (-t2_p * t2_p * y * (2.0 + y) * inv_D2);
        const double dA_dec = (A_p * exp(u_ec)) / (gam_p * em1);
        dH_dec = dH_dA * dA_dec;
    }
    const double rho_dH_drho =
        -(7.0 / 3.0) * t2_p * dH_dt2 + dH_dec * (-(rs / 3.0) * dec_drs);
    const double ec_pbe = ec_lda + H;
    const double vc_r = vc_lda + H + rho_dH_drho;
    const double vc_g = rho * dH_dt2 / (denom_t * denom_t);

    *ex_out = ex_pbe + ec_pbe;
    *vr_out = vx_r + vc_r;
    *vg_out = vx_g + vc_g;
}

static int cvs_ref_dft_pbe_f64(const cvs_mol *m, const float *grid, uint32_t ng,
                               const float *P, double rho_tol, double *vxc_out,
                               double *exc_out, double *ne_out)
{
    const uint32_t n = m->basis.n_bf;
    const uint32_t ns = m->basis.n_shells;
    const size_t nn = (size_t)n * n;
    double *t_vxc = (double *)calloc((size_t)CVS_CPU_THREADS * nn, sizeof(double));
    double *t_phi = (double *)calloc((size_t)CVS_CPU_THREADS * n * 4u, sizeof(double));
    double *t_exc = (double *)calloc(CVS_CPU_THREADS, sizeof(double));
    double *t_ne = (double *)calloc(CVS_CPU_THREADS, sizeof(double));
    if (!t_vxc || !t_phi || !t_exc || !t_ne) {
        free(t_vxc); free(t_phi); free(t_exc); free(t_ne);
        return 0;
    }
    dispatch_apply(
        CVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t tid) {
            const uint32_t lo = (uint32_t)(((uint64_t)ng * tid) / CVS_CPU_THREADS);
            const uint32_t hi =
                (uint32_t)(((uint64_t)ng * (tid + 1u)) / CVS_CPU_THREADS);
            double *loc_v = t_vxc + tid * nn;
            double *phi = t_phi + tid * ((size_t)n * 4u);
            double *dpx = phi + n, *dpy = phi + 2u * n, *dpz = phi + 3u * n;
            double le = 0.0, lne = 0.0;
            for (uint32_t g = lo; g < hi; g++) {
                const double gx = (double)grid[4u * g + 0u];
                const double gy = (double)grid[4u * g + 1u];
                const double gz = (double)grid[4u * g + 2u];
                const double wg = (double)grid[4u * g + 3u];
                if (wg == 0.0) continue;
                for (uint32_t s = 0u; s < ns; s++) {
                    const uint32_t L = m->smeta[4u * s + 0u];
                    const uint32_t p0 = m->smeta[4u * s + 1u];
                    const uint32_t np = m->smeta[4u * s + 2u];
                    const uint32_t bf0 = m->smeta[4u * s + 3u];
                    const double dx = gx - (double)m->sgeom[4u * s + 0u];
                    const double dy = gy - (double)m->sgeom[4u * s + 1u];
                    const double dz = gz - (double)m->sgeom[4u * s + 2u];
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    double rad = 0.0, drad = 0.0;
                    for (uint32_t k = 0u; k < np; k++) {
                        const double a = (double)m->prims[2u * (p0 + k)];
                        const double c = (double)m->prims[2u * (p0 + k) + 1u];
                        const double e = c * exp(-a * r2);
                        rad += e;
                        drad += (-2.0 * a) * e;
                    }
                    if (L == 0u) {
                        phi[bf0] = rad;
                        dpx[bf0] = drad * dx;
                        dpy[bf0] = drad * dy;
                        dpz[bf0] = drad * dz;
                    } else if (L == 1u) {
                        phi[bf0 + 0u] = dx * rad;
                        phi[bf0 + 1u] = dy * rad;
                        phi[bf0 + 2u] = dz * rad;
                        dpx[bf0 + 0u] = rad + dx * dx * drad;
                        dpy[bf0 + 0u] = dx * dy * drad;
                        dpz[bf0 + 0u] = dx * dz * drad;
                        dpx[bf0 + 1u] = dy * dx * drad;
                        dpy[bf0 + 1u] = rad + dy * dy * drad;
                        dpz[bf0 + 1u] = dy * dz * drad;
                        dpx[bf0 + 2u] = dz * dx * drad;
                        dpy[bf0 + 2u] = dz * dy * drad;
                        dpz[bf0 + 2u] = rad + dz * dz * drad;
                    }
                }
                double rho = 0.0, grx = 0.0, gry = 0.0, grz = 0.0;
                for (uint32_t mu = 0u; mu < n; mu++) {
                    const double pm = phi[mu];
                    const double dmx = dpx[mu], dmy = dpy[mu], dmz = dpz[mu];
                    if (pm == 0.0 && dmx == 0.0 && dmy == 0.0 && dmz == 0.0)
                        continue;
                    double u = 0.0;
                    const float *Prow = P + (size_t)mu * n;
                    for (uint32_t nu = 0u; nu < n; nu++) {
                        u += (double)Prow[nu] * phi[nu];
                    }
                    rho += pm * u;
                    grx += 2.0 * dmx * u;
                    gry += 2.0 * dmy * u;
                    grz += 2.0 * dmz * u;
                }
                if (rho <= rho_tol) continue;
                const double gam = grx * grx + gry * gry + grz * grz;
                double ex = 0.0, vr = 0.0, vg = 0.0;
                cvs_pbe_f64(rho, gam, &ex, &vr, &vg);
                le += wg * rho * ex;
                lne += wg * rho;
                const double c_r = 0.5 * wg * vr;
                const double c_gx = 2.0 * wg * vg * grx;
                const double c_gy = 2.0 * wg * vg * gry;
                const double c_gz = 2.0 * wg * vg * grz;
                for (uint32_t mu = 0u; mu < n; mu++) {
                    const double pm = phi[mu];
                    const double wm = c_r * pm + c_gx * dpx[mu] +
                                      c_gy * dpy[mu] + c_gz * dpz[mu];
                    if (pm == 0.0 && wm == 0.0) continue;
                    double *vrow = loc_v + (size_t)mu * n;
                    for (uint32_t nu = 0u; nu < n; nu++) {
                        vrow[nu] += phi[nu] * wm;
                    }
                }
            }
            t_exc[tid] = le;
            t_ne[tid] = lne;
        });
    memset(vxc_out, 0, nn * sizeof(double));
    double exc = 0.0, ne = 0.0;
    for (uint32_t t = 0u; t < CVS_CPU_THREADS; t++) {
        exc += t_exc[t];
        ne += t_ne[t];
        const double *src = t_vxc + (size_t)t * nn;
        for (size_t i = 0u; i < nn; i++) vxc_out[i] += src[i];
    }
    // Exact V^xc = M + M^T (with 0.5 on vr and 2.0 on vg in M)
    for (uint32_t i = 0u; i < n; i++) {
        vxc_out[(size_t)i * n + i] *= 2.0;
        for (uint32_t j = i + 1u; j < n; j++) {
            double s = vxc_out[(size_t)i * n + j] + vxc_out[(size_t)j * n + i];
            vxc_out[(size_t)i * n + j] = s;
            vxc_out[(size_t)j * n + i] = s;
        }
    }
    *exc_out = exc;
    *ne_out = ne;
    free(t_vxc); free(t_phi); free(t_exc); free(t_ne);
    return 1;
}

static int cvs_ref_rhf_scf_f64(const cvs_mol *m, uint32_t max_iter,
                               double e_tol, double c_tol, double s_tol,
                               double *P_out, double *F_out, double *e_tot_out)
{
    const uint32_t n = m->basis.n_bf;
    const size_t nn = (size_t)n * n;
    const uint32_t n_occ = m->n_electrons / 2u;
    const uint32_t diis_cap = 8u;

    // Nuclear repulsion
    double e_nuc = 0.0;
    for (uint32_t a = 0u; a < m->basis.n_atoms; a++) {
        double qa = (double)m->atoms[4u * a + 3u];
        for (uint32_t c = a + 1u; c < m->basis.n_atoms; c++) {
            double qc = (double)m->atoms[4u * c + 3u];
            double dx = (double)m->atoms[4u * a + 0u] - (double)m->atoms[4u * c + 0u];
            double dy = (double)m->atoms[4u * a + 1u] - (double)m->atoms[4u * c + 1u];
            double dz = (double)m->atoms[4u * a + 2u] - (double)m->atoms[4u * c + 2u];
            e_nuc += (qa * qc) / sqrt(dx * dx + dy * dy + dz * dz);
        }
    }

    double *S = (double *)calloc(nn, sizeof(double));
    double *T = (double *)calloc(nn, sizeof(double));
    double *V = (double *)calloc(nn, sizeof(double));
    double *H = (double *)calloc(nn, sizeof(double));
    double *X = (double *)calloc(nn, sizeof(double));
    double *U = (double *)calloc(nn, sizeof(double));
    double *Us = (double *)calloc(nn, sizeof(double));
    double *W1 = (double *)calloc(nn, sizeof(double));
    double *W2 = (double *)calloc(nn, sizeof(double));
    double *C = (double *)calloc(nn, sizeof(double));
    double *J = (double *)calloc(nn, sizeof(double));
    double *K = (double *)calloc(nn, sizeof(double));
    double *Rao = (double *)calloc(nn, sizeof(double));
    double *F_use = (double *)calloc(nn, sizeof(double));
    double *dF = (double *)calloc(diis_cap * nn, sizeof(double));
    double *dE = (double *)calloc(diis_cap * nn, sizeof(double));
    double *ev = (double *)calloc(n, sizeof(double));
    float *Pf = (float *)calloc(nn, sizeof(float));
    __LAPACK_int ln = (__LAPACK_int)n;
    __LAPACK_int lwork = 1 + 6 * ln + 2 * ln * ln;
    __LAPACK_int liwork = 3 + 5 * ln;
    double *work = (double *)malloc((size_t)lwork * sizeof(double));
    __LAPACK_int *iwork = (__LAPACK_int *)malloc((size_t)liwork * sizeof(__LAPACK_int));
    int ok = (S && T && V && H && X && U && Us && W1 && W2 && C && J && K &&
              Rao && F_use && dF && dE && ev && Pf && work && iwork);
    if (!ok) goto done;

    cvs_ref_one_electron_f64(m, S, T, V);
    for (size_t i = 0u; i < nn; i++) H[i] = T[i] + V[i];

    // Lowdin X = S^(-1/2) via dsyevd_ (symmetric matrix => col-major == row-major)
    memcpy(U, S, nn * sizeof(double));
    __LAPACK_int linfo = 0;
    dsyevd_("V", "L", &ln, U, &ln, ev, work, &lwork, iwork, &liwork, &linfo);
    if (linfo != 0) { ok = 0; goto done; }
    for (uint32_t k = 0u; k < n; k++) {
        if (ev[k] <= 1.0e-7) { ok = 0; goto done; }
        double isq = 1.0 / sqrt(ev[k]);
        for (uint32_t i = 0u; i < n; i++) Us[(size_t)k * n + i] = U[(size_t)k * n + i] * isq;
    }
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)n, (int)n, (int)n,
                1.0, Us, (int)n, U, (int)n, 0.0, X, (int)n);

    // Core Hamiltonian guess
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n, (int)n,
                1.0, H, (int)n, X, (int)n, 0.0, W1, (int)n);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n, (int)n,
                1.0, X, (int)n, W1, (int)n, 0.0, W2, (int)n);
    for (uint32_t i = 0u; i < n; i++)
        for (uint32_t j = i + 1u; j < n; j++) {
            double a = 0.5 * (W2[(size_t)i * n + j] + W2[(size_t)j * n + i]);
            W2[(size_t)i * n + j] = a;
            W2[(size_t)j * n + i] = a;
        }
    dsyevd_("V", "L", &ln, W2, &ln, ev, work, &lwork, iwork, &liwork, &linfo);
    if (linfo != 0) { ok = 0; goto done; }
    // W2 has eigenvectors in rows (column-major cols); C = X * W2^T
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n, (int)n, (int)n,
                1.0, X, (int)n, W2, (int)n, 0.0, C, (int)n);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n, (int)n, (int)n_occ,
                2.0, C, (int)n, C, (int)n, 0.0, P_out, (int)n);

    double e_elec = 0.0, e_prev = 0.0;
    uint32_t dcnt = 0u, dhead = 0u;
    for (uint32_t it = 0u; it < max_iter; it++) {
        for (size_t i = 0u; i < nn; i++) Pf[i] = (float)P_out[i];
        if (!cvs_ref_fock_f64(m, Pf, s_tol, J, K)) { ok = 0; goto done; }
        double ee = 0.0;
        for (size_t i = 0u; i < nn; i++) {
            F_out[i] = H[i] + J[i] - 0.5 * K[i];
            ee += P_out[i] * (H[i] + F_out[i]);
        }
        e_elec = 0.5 * ee;

        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n,
                    (int)n, 1.0, F_out, (int)n, P_out, (int)n, 0.0, W1, (int)n);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n,
                    (int)n, 1.0, W1, (int)n, S, (int)n, 0.0, W2, (int)n);
        double c2 = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = 0u; j < n; j++) {
                double r = W2[(size_t)i * n + j] - W2[(size_t)j * n + i];
                Rao[(size_t)i * n + j] = r;
                c2 += r * r;
            }
        }
        double cnorm = sqrt(c2);
        if (it > 0u && cnorm <= c_tol && fabs(e_elec - e_prev) <= e_tol) break;
        e_prev = e_elec;

        // DIIS in orthonormal basis E = X * Rao * X
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n,
                    (int)n, 1.0, Rao, (int)n, X, (int)n, 0.0, W1, (int)n);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n,
                    (int)n, 1.0, X, (int)n, W1, (int)n, 0.0, W2, (int)n);
        memcpy(dF + (size_t)dhead * nn, F_out, nn * sizeof(double));
        memcpy(dE + (size_t)dhead * nn, W2, nn * sizeof(double));
        dhead = (dhead + 1u) % diis_cap;
        if (dcnt < diis_cap) dcnt++;

        int diis_ok = 0;
        double coef[12] = {0};
        if (dcnt >= 2u) {
            uint32_t dim = dcnt + 1u;
            double B[13 * 13] = {0}, rhs[13] = {0};
            for (uint32_t i = 0u; i < dcnt; i++) {
                for (uint32_t j = i; j < dcnt; j++) {
                    double v = cblas_ddot((int)nn, dE + (size_t)i * nn, 1,
                                          dE + (size_t)j * nn, 1);
                    B[i * dim + j] = v;
                    B[j * dim + i] = v;
                }
                B[i * dim + dcnt] = -1.0;
                B[dcnt * dim + i] = -1.0;
            }
            rhs[dcnt] = -1.0;
            // Small Gaussian elimination with partial pivoting
            diis_ok = 1;
            for (uint32_t k = 0u; k < dim; k++) {
                uint32_t piv = k;
                double mx = fabs(B[k * dim + k]);
                for (uint32_t r = k + 1u; r < dim; r++) {
                    double av = fabs(B[r * dim + k]);
                    if (av > mx) { mx = av; piv = r; }
                }
                if (!isfinite(mx) || mx < 1.0e-28) { diis_ok = 0; break; }
                if (piv != k) {
                    for (uint32_t j = k; j < dim; j++) {
                        double t = B[k * dim + j];
                        B[k * dim + j] = B[piv * dim + j];
                        B[piv * dim + j] = t;
                    }
                    double tr = rhs[k]; rhs[k] = rhs[piv]; rhs[piv] = tr;
                }
                for (uint32_t r = k + 1u; r < dim; r++) {
                    double f = B[r * dim + k] / B[k * dim + k];
                    for (uint32_t j = k + 1u; j < dim; j++)
                        B[r * dim + j] -= f * B[k * dim + j];
                    rhs[r] -= f * rhs[k];
                }
            }
            double sol[13] = {0};
            if (diis_ok) {
                for (int i = (int)dim - 1; i >= 0; i--) {
                    double s = rhs[i];
                    for (uint32_t j = (uint32_t)i + 1u; j < dim; j++)
                        s -= B[(uint32_t)i * dim + j] * sol[j];
                    sol[i] = s / B[(uint32_t)i * dim + (uint32_t)i];
                    if (!isfinite(sol[i])) { diis_ok = 0; break; }
                }
            }
            if (diis_ok) {
                double cs = 0.0;
                for (uint32_t i = 0u; i < dcnt; i++) {
                    coef[i] = sol[i];
                    cs += sol[i];
                    if (fabs(sol[i]) > 1e4) diis_ok = 0;
                }
                if (fabs(cs - 1.0) > 1e-4) diis_ok = 0;
            }
        }
        if (diis_ok) {
            memset(F_use, 0, nn * sizeof(double));
            for (uint32_t i = 0u; i < dcnt; i++) {
                cblas_daxpy((int)nn, coef[i], dF + (size_t)i * nn, 1, F_use, 1);
            }
        } else {
            memcpy(F_use, F_out, nn * sizeof(double));
        }

        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n,
                    (int)n, 1.0, F_use, (int)n, X, (int)n, 0.0, W1, (int)n);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n,
                    (int)n, 1.0, X, (int)n, W1, (int)n, 0.0, W2, (int)n);
        for (uint32_t i = 0u; i < n; i++)
            for (uint32_t j = i + 1u; j < n; j++) {
                double a = 0.5 * (W2[(size_t)i * n + j] + W2[(size_t)j * n + i]);
                W2[(size_t)i * n + j] = a;
                W2[(size_t)j * n + i] = a;
            }
        dsyevd_("V", "L", &ln, W2, &ln, ev, work, &lwork, iwork, &liwork, &linfo);
        if (linfo != 0) { ok = 0; goto done; }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n, (int)n,
                    (int)n, 1.0, X, (int)n, W2, (int)n, 0.0, C, (int)n);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n, (int)n,
                    (int)n_occ, 2.0, C, (int)n, C, (int)n, 0.0, P_out, (int)n);
    }
    *e_tot_out = e_elec + e_nuc;

done:
    free(S); free(T); free(V); free(H); free(X); free(U); free(Us);
    free(W1); free(W2); free(C); free(J); free(K); free(Rao); free(F_use);
    free(dF); free(dE); free(ev); free(Pf); free(work); free(iwork);
    return ok;
}

// ---------------------------------------------------------------------------
// Float32 Precomputed Basis-Pair Scratch for Apple Baselines (Zero-Malloc!)
// ---------------------------------------------------------------------------

typedef struct cvs_pprim_f {
    float g, px, py, pz, cck;
    float Ex[3], Ey[3], Ez[3];
} cvs_pprim_f;

typedef struct cvs_bfpair_f {
    uint16_t a, b;
    uint8_t lx, ly, lz, np;
    float ncart;
    float q_bound;
    cvs_pprim_f pp[9];
} cvs_bfpair_f;

// ---------------------------------------------------------------------------
// Benchmark State & Release
// ---------------------------------------------------------------------------

typedef struct chem_vs_state {
    cvs_kind kind;
    cvs_cand base_cand;
    uint32_t dim0;
    uint32_t dim1;

    bm_gpu_chem *eng;
    cvs_mol mol;

    // Parameter structs
    bm_chem_one_electron_params oep;
    bm_chem_eri_params erip;
    bm_chem_fock_params fp;
    bm_chem_rhf_scf_params scfp;
    bm_chem_dft_xc_params dftp;

    // OURS Metal shared buffers
    id<MTLBuffer> o_atoms, o_sgeom, o_smeta, o_prims;
    id<MTLBuffer> o_quartets, o_grid, o_dens_in;
    id<MTLBuffer> o_s_out, o_t_out, o_v_out;
    id<MTLBuffer> o_eri_out;
    id<MTLBuffer> o_j_out, o_k_out;
    id<MTLBuffer> o_p_out, o_f_out, o_eps_out, o_c_out, o_en_out;
    id<MTLBuffer> o_vxc_out, o_exc_out;

    // BASE independent host copies of inputs & outputs
    float *b_atoms, *b_sgeom, *b_prims, *b_grid, *b_dens_in;
    uint32_t *b_smeta, *b_quartets;
    float *b_s_out, *b_t_out, *b_v_out;
    float *b_eri_out;
    float *b_j_out, *b_k_out;
    float *b_p_out, *b_f_out, *b_eps_out, *b_c_out, *b_en_out;
    float *b_vxc_out, *b_exc_out;

    // Pre-allocated zero-malloc CPU/Accelerate baseline scratch
    float *sc_vf;      // [10 * CVS_VFORCE_CHUNK * 16]
    cvs_bfpair_f *sc_pairs;
    uint32_t *sc_sym_map, *sc_sym_list, *sc_roff, *sc_rnbr, *sc_rpidx, *sc_rcur;
    float *sc_psym;
    // SCF scratch (Accelerate $NEWLAPACK + cblas_sgemm)
    float *sc_S, *sc_T, *sc_V, *sc_H, *sc_X, *sc_U, *sc_Us;
    float *sc_W1, *sc_W2, *sc_J, *sc_K, *sc_Rao, *sc_Fuse, *sc_dF, *sc_dE;
    float *sc_swork;
    __LAPACK_int *sc_iwork;
    __LAPACK_int sc_lwork, sc_liwork;
    // MPSMatrixMultiplication SCF scratch
    id<MTLBuffer> mps_A, mps_B, mps_C;
    MPSMatrixMultiplication *mps_mm_nn;
    MPSMatrixMultiplication *mps_mm_nt;
    // DFT CPU chunk scratch
    float *sc_phi, *sc_dpx, *sc_dpy, *sc_dpz;
    float *sc_U_dft, *sc_W_dft, *sc_M_dft;
    float *sc_dft_vf;

    // MPSGraph baseline state (for DFT XC & ERI)
    int has_mpsg;
    uint32_t mpsg_chunk;
    MPSGraph *mg_graph;
    MPSGraphTensor *mg_in0, *mg_in1, *mg_in2, *mg_in3, *mg_in4, *mg_in5;
    MPSGraphTensor *mg_out0, *mg_out1, *mg_out2;
    MPSGraphExecutionDescriptor *mg_ed_l1, *mg_ed_l0;
    MPSGraphExecutable *mg_ex_l1, *mg_ex_l0;
    // MPSGraph DFT buffers
    id<MTLBuffer> mg_sh_xyz, mg_sh_a, mg_sh_c, mg_sh_dir;
    id<MTLBuffer> mg_grid_blk, mg_P_buf, mg_vxc_buf, mg_exc_buf, mg_ne_buf;
    // MPSGraph ERI buffers (pre-packed per-bf primitive tables)
    id<MTLBuffer> mg_bf_xyz, mg_bf_a, mg_bf_c, mg_bf_dir;
    id<MTLBuffer> mg_q_blk, mg_eri_blk;
} chem_vs_state;

static void cvs_release(void *ptr)
{
    chem_vs_state *st = (chem_vs_state *)ptr;
    if (!st) return;
    @autoreleasepool {
        if (st->eng) bm_gpu_chem_free(st->eng);
        cvs_mol_free(&st->mol);

        st->o_atoms = nil; st->o_sgeom = nil; st->o_smeta = nil; st->o_prims = nil;
        st->o_quartets = nil; st->o_grid = nil; st->o_dens_in = nil;
        st->o_s_out = nil; st->o_t_out = nil; st->o_v_out = nil;
        st->o_eri_out = nil; st->o_j_out = nil; st->o_k_out = nil;
        st->o_p_out = nil; st->o_f_out = nil; st->o_eps_out = nil;
        st->o_c_out = nil; st->o_en_out = nil;
        st->o_vxc_out = nil; st->o_exc_out = nil;

        free(st->b_atoms); free(st->b_sgeom); free(st->b_smeta); free(st->b_prims);
        free(st->b_quartets); free(st->b_grid); free(st->b_dens_in);
        free(st->b_s_out); free(st->b_t_out); free(st->b_v_out);
        free(st->b_eri_out); free(st->b_j_out); free(st->b_k_out);
        free(st->b_p_out); free(st->b_f_out); free(st->b_eps_out);
        free(st->b_c_out); free(st->b_en_out);
        free(st->b_vxc_out); free(st->b_exc_out);

        free(st->sc_vf); free(st->sc_pairs); free(st->sc_sym_map);
        free(st->sc_sym_list); free(st->sc_roff); free(st->sc_rnbr);
        free(st->sc_rpidx); free(st->sc_rcur); free(st->sc_psym);

        free(st->sc_S); free(st->sc_T); free(st->sc_V); free(st->sc_H);
        free(st->sc_X); free(st->sc_U); free(st->sc_Us);
        free(st->sc_W1); free(st->sc_W2); free(st->sc_J); free(st->sc_K);
        free(st->sc_Rao); free(st->sc_Fuse); free(st->sc_dF); free(st->sc_dE);
        free(st->sc_swork); free(st->sc_iwork);

        st->mps_A = nil; st->mps_B = nil; st->mps_C = nil;
        st->mps_mm_nn = nil; st->mps_mm_nt = nil;

        free(st->sc_phi); free(st->sc_dpx); free(st->sc_dpy); free(st->sc_dpz);
        free(st->sc_U_dft); free(st->sc_W_dft); free(st->sc_M_dft);
        free(st->sc_dft_vf);

        st->mg_graph = nil;
        st->mg_in0 = nil; st->mg_in1 = nil; st->mg_in2 = nil;
        st->mg_in3 = nil; st->mg_in4 = nil; st->mg_in5 = nil;
        st->mg_out0 = nil; st->mg_out1 = nil; st->mg_out2 = nil;
        st->mg_ed_l1 = nil; st->mg_ed_l0 = nil;
        st->mg_ex_l1 = nil; st->mg_ex_l0 = nil;
        st->mg_sh_xyz = nil; st->mg_sh_a = nil; st->mg_sh_c = nil; st->mg_sh_dir = nil;
        st->mg_grid_blk = nil; st->mg_P_buf = nil;
        st->mg_vxc_buf = nil; st->mg_exc_buf = nil; st->mg_ne_buf = nil;
        st->mg_bf_xyz = nil; st->mg_bf_a = nil; st->mg_bf_c = nil; st->mg_bf_dir = nil;
        st->mg_q_blk = nil; st->mg_eri_blk = nil;
        free(st);
    }
}

// ---------------------------------------------------------------------------
// Fast Float32 Boys & Analytical Recurrences for Apple CPU/Accelerate Baselines
// ---------------------------------------------------------------------------

static inline void cvs_boys_f32(uint32_t mmax, float T, float *out)
{
    if (T < 1.0e-7f) {
        for (uint32_t m = 0u; m <= mmax; m++) out[m] = 1.0f / (float)(2u * m + 1u);
        return;
    }
    if (T < 25.0f) {
        float term = 1.0f / (float)(2u * mmax + 1u);
        float sum = term;
        for (uint32_t k = 1u; k <= 45u; k++) {
            term *= (2.0f * T) / (float)(2u * mmax + 2u * k + 1u);
            sum += term;
            if (term <= 1.0e-8f * sum) break;
        }
        float emt = expf(-T);
        out[mmax] = emt * sum;
        for (int m = (int)mmax - 1; m >= 0; m--) {
            out[m] = (2.0f * T * out[m + 1] + emt) / (float)(2 * m + 1);
        }
    } else {
        float inv_2t = 0.5f / T;
        float f = 0.88622692545f / sqrtf(T);
        out[0] = f;
        for (uint32_t m = 1u; m <= mmax; m++) {
            f *= (float)(2u * m - 1u) * inv_2t;
            out[m] = f;
        }
    }
}

static inline void cvs_hermite_e1d_f32(uint32_t la, uint32_t lb, float pa,
                                       float pb, float inv_2g,
                                       float E[3][3][5])
{
    for (uint32_t i = 0u; i <= la; i++)
        for (uint32_t j = 0u; j <= lb; j++)
            for (uint32_t t = 0u; t <= la + lb; t++) E[i][j][t] = 0.0f;
    E[0][0][0] = 1.0f;
    for (uint32_t i = 1u; i <= la; i++) {
        for (uint32_t t = 0u; t <= i; t++) {
            float v = pa * E[i - 1u][0][t];
            if (t > 0u) v += inv_2g * E[i - 1u][0][t - 1u];
            if (t + 1u <= i - 1u) v += (float)(t + 1u) * E[i - 1u][0][t + 1u];
            E[i][0][t] = v;
        }
    }
    for (uint32_t j = 1u; j <= lb; j++) {
        for (uint32_t i = 0u; i <= la; i++) {
            for (uint32_t t = 0u; t <= i + j; t++) {
                float v = pb * E[i][j - 1u][t];
                if (t > 0u) v += inv_2g * E[i][j - 1u][t - 1u];
                if (t + 1u <= i + j - 1u)
                    v += (float)(t + 1u) * E[i][j - 1u][t + 1u];
                E[i][j][t] = v;
            }
        }
    }
}

static inline void cvs_axis_contract_f32(uint32_t l_ax, uint32_t rem,
                                         float d_ax, const float *W,
                                         const float *in_r, float *out_r)
{
    float prev[9], cur[9];
    const uint32_t mmax = l_ax + rem;
    for (uint32_t n = 0u; n <= rem; n++) out_r[n] = W[0] * in_r[n];
    if (l_ax == 0u) return;
    for (uint32_t n = 0u; n <= mmax; n++) prev[n] = in_r[n];
    for (uint32_t n = 0u; n + 1u <= mmax; n++) cur[n] = d_ax * in_r[n + 1u];
    for (uint32_t n = 0u; n <= rem; n++) out_r[n] += W[1] * cur[n];
    for (uint32_t k = 2u; k <= l_ax; k++) {
        float nxt[9];
        const uint32_t lim = mmax - k;
        const float km1 = (float)(k - 1u);
        for (uint32_t n = 0u; n <= lim; n++)
            nxt[n] = d_ax * cur[n + 1u] + km1 * prev[n + 1u];
        for (uint32_t n = 0u; n <= rem; n++) out_r[n] += W[k] * nxt[n];
        for (uint32_t n = 0u; n <= lim + 1u; n++) prev[n] = cur[n];
        for (uint32_t n = 0u; n <= lim; n++) cur[n] = nxt[n];
    }
}

static inline float cvs_ov1d_f32(uint32_t la, uint32_t lb, float pa, float pb,
                                 float inv_2g)
{
    float ov[3][5];
    ov[0][0] = 1.0f;
    for (uint32_t i = 1u; i <= la; i++) {
        float v = pa * ov[i - 1u][0];
        if (i > 1u) v += inv_2g * (float)(i - 1u) * ov[i - 2u][0];
        ov[i][0] = v;
    }
    for (uint32_t j = 1u; j <= lb; j++) {
        for (uint32_t i = 0u; i <= la; i++) {
            float v = pb * ov[i][j - 1u];
            if (i > 0u) v += inv_2g * (float)i * ov[i - 1u][j - 1u];
            if (j > 1u) v += inv_2g * (float)(j - 1u) * ov[i][j - 2u];
            ov[i][j] = v;
        }
    }
    return ov[la][lb];
}

// ---------------------------------------------------------------------------
// Apple Baseline 1: One-Electron (S, T, V) — 10-core vForce & 10-core GCD
// ---------------------------------------------------------------------------

static void base_one_electron_cpu(chem_vs_state *st, const float *atoms,
                                  const float *sgeom, const uint32_t *smeta,
                                  const float *prims, float *S, float *T,
                                  float *V, int use_vforce)
{
    const uint32_t n = st->mol.basis.n_bf;
    const uint32_t ns = st->mol.basis.n_shells;
    const uint32_t na = st->mol.basis.n_atoms;
    float *vf_all = st->sc_vf;

    dispatch_apply(
        CVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t tid) {
            float *vf_t = vf_all + tid * (CVS_VFORCE_CHUNK * 16u);
            float *t_in = vf_t;
            float *t_exp = vf_t + CVS_VFORCE_CHUNK;
            float *t_sq = vf_t + 2u * CVS_VFORCE_CHUNK;
            float *t_erf = vf_t + 3u * CVS_VFORCE_CHUNK;

            for (uint32_t sa = (uint32_t)tid; sa < ns; sa += CVS_CPU_THREADS) {
                const uint32_t la = smeta[4u * sa + 0u];
                const uint32_t pa0 = smeta[4u * sa + 1u];
                const uint32_t npa = smeta[4u * sa + 2u];
                const uint32_t bfa0 = smeta[4u * sa + 3u];
                const uint32_t nca = bm_chem_shell_ncart(la);
                const float ax = sgeom[4u * sa + 0u], ay = sgeom[4u * sa + 1u],
                            az = sgeom[4u * sa + 2u];
                for (uint32_t sb = sa; sb < ns; sb++) {
                    const uint32_t lb = smeta[4u * sb + 0u];
                    const uint32_t pb0 = smeta[4u * sb + 1u];
                    const uint32_t npb = smeta[4u * sb + 2u];
                    const uint32_t bfb0 = smeta[4u * sb + 3u];
                    const uint32_t ncb = bm_chem_shell_ncart(lb);
                    const float bx = sgeom[4u * sb + 0u],
                                by = sgeom[4u * sb + 1u],
                                bz = sgeom[4u * sb + 2u];
                    const float ab2 = (ax - bx) * (ax - bx) +
                                      (ay - by) * (ay - by) +
                                      (az - bz) * (az - bz);
                    float sloc[36] = {0}, tloc[36] = {0}, vloc[36] = {0};
                    const uint32_t ltot = la + lb;

                    for (uint32_t ip = 0u; ip < npa; ip++) {
                        const float alpha = prims[2u * (pa0 + ip)];
                        const float ca = prims[2u * (pa0 + ip) + 1u];
                        for (uint32_t jp = 0u; jp < npb; jp++) {
                            const float beta = prims[2u * (pb0 + jp)];
                            const float cb = prims[2u * (pb0 + jp) + 1u];
                            const float g = alpha + beta;
                            const float inv_g = 1.0f / g;
                            const float inv_2g = 0.5f * inv_g;
                            const float kab = expf(-(alpha * beta * inv_g) * ab2);
                            const float cc = ca * cb * kab;
                            const float px = (alpha * ax + beta * bx) * inv_g;
                            const float py = (alpha * ay + beta * by) * inv_g;
                            const float pz = (alpha * az + beta * bz) * inv_g;
                            const float pax = px - ax, pay = py - ay,
                                        paz = pz - az;
                            const float pbx = px - bx, pby = py - by,
                                        pbz = pz - bz;
                            const float pig = sqrtf((float)CVS_PI * inv_g);
                            const float s_pref = cc * pig * pig * pig;
                            const float v_pref = cc * (2.0f * (float)CVS_PI * inv_g);

                            float Ex[3][3][5], Ey[3][3][5], Ez[3][3][5];
                            cvs_hermite_e1d_f32(la, lb, pax, pbx, inv_2g, Ex);
                            cvs_hermite_e1d_f32(la, lb, pay, pby, inv_2g, Ey);
                            cvs_hermite_e1d_f32(la, lb, paz, pbz, inv_2g, Ez);

                            for (uint32_t ci = 0u; ci < nca; ci++) {
                                uint32_t lxa = k_cvs_lx[la][ci],
                                         lya = k_cvs_ly[la][ci],
                                         lza = k_cvs_lz[la][ci];
                                for (uint32_t cj = 0u; cj < ncb; cj++) {
                                    uint32_t lxb = k_cvs_lx[lb][cj],
                                             lyb = k_cvs_ly[lb][cj],
                                             lzb = k_cvs_lz[lb][cj];
                                    float sx = Ex[lxa][lxb][0],
                                          sy = Ey[lya][lyb][0],
                                          sz = Ez[lza][lzb][0];
                                    uint32_t idx = ci * ncb + cj;
                                    sloc[idx] += s_pref * sx * sy * sz;
                                    float tx =
                                        beta * (float)(2u * lxb + 1u) * sx -
                                        2.0f * beta * beta *
                                            cvs_ov1d_f32(lxa, lxb + 2u, pax,
                                                         pbx, inv_2g);
                                    float ty =
                                        beta * (float)(2u * lyb + 1u) * sy -
                                        2.0f * beta * beta *
                                            cvs_ov1d_f32(lya, lyb + 2u, pay,
                                                         pby, inv_2g);
                                    float tz =
                                        beta * (float)(2u * lzb + 1u) * sz -
                                        2.0f * beta * beta *
                                            cvs_ov1d_f32(lza, lzb + 2u, paz,
                                                         pbz, inv_2g);
                                    tloc[idx] += s_pref * (tx * sy * sz +
                                                           sx * ty * sz +
                                                           sx * sy * tz);
                                }
                            }

                            if (use_vforce && na >= 8u) {
                                // Batch atoms in chunks using Accelerate vForce
                                for (uint32_t a0 = 0u; a0 < na;
                                     a0 += CVS_VFORCE_CHUNK) {
                                    uint32_t cnt = na - a0;
                                    if (cnt > CVS_VFORCE_CHUNK)
                                        cnt = CVS_VFORCE_CHUNK;
                                    for (uint32_t k = 0u; k < cnt; k++) {
                                        float pcx = px - atoms[4u * (a0 + k) + 0u];
                                        float pcy = py - atoms[4u * (a0 + k) + 1u];
                                        float pcz = pz - atoms[4u * (a0 + k) + 2u];
                                        float tv = g * (pcx * pcx + pcy * pcy + pcz * pcz);
                                        t_in[k] = tv;
                                        t_exp[k] = -tv;
                                    }
                                    int icnt = (int)cnt;
                                    vvexpf(t_exp, t_exp, &icnt);
                                    vvsqrtf(t_sq, t_in, &icnt);
                                    for (uint32_t k = 0u; k < cnt; k++) {
                                        t_erf[k] = erff(t_sq[k]);
                                    }
                                    for (uint32_t k = 0u; k < cnt; k++) {
                                        float za = atoms[4u * (a0 + k) + 3u];
                                        if (za == 0.0f) continue;
                                        float pcx = px - atoms[4u * (a0 + k) + 0u];
                                        float pcy = py - atoms[4u * (a0 + k) + 1u];
                                        float pcz = pz - atoms[4u * (a0 + k) + 2u];
                                        float tv = t_in[k];
                                        float Fv[5], r0[5];
                                        if (tv < 1.5f) {
                                            cvs_boys_f32(ltot, tv, Fv);
                                        } else {
                                            float emt = t_exp[k];
                                            float f0 = 0.88622692545f *
                                                       t_erf[k] / t_sq[k];
                                            Fv[0] = f0;
                                            float inv2t = 0.5f / tv;
                                            for (uint32_t mm = 0u; mm < ltot; mm++) {
                                                Fv[mm + 1u] =
                                                    ((float)(2u * mm + 1u) * Fv[mm] -
                                                     emt) * inv2t;
                                            }
                                        }
                                        float pw = 1.0f, m2g = -2.0f * g;
                                        for (uint32_t mm = 0u; mm <= ltot; mm++) {
                                            r0[mm] = pw * Fv[mm];
                                            pw *= m2g;
                                        }
                                        float vp = -za * v_pref;
                                        for (uint32_t ci = 0u; ci < nca; ci++) {
                                            uint32_t lxa = k_cvs_lx[la][ci],
                                                     lya = k_cvs_ly[la][ci],
                                                     lza = k_cvs_lz[la][ci];
                                            for (uint32_t cj = 0u; cj < ncb; cj++) {
                                                uint32_t lxb = k_cvs_lx[lb][cj],
                                                         lyb = k_cvs_ly[lb][cj],
                                                         lzb = k_cvs_lz[lb][cj];
                                                float b1[5], b2[5], b3[1];
                                                cvs_axis_contract_f32(
                                                    lxa + lxb, lya + lyb + lza + lzb,
                                                    pcx, Ex[lxa][lxb], r0, b1);
                                                cvs_axis_contract_f32(
                                                    lya + lyb, lza + lzb, pcy,
                                                    Ey[lya][lyb], b1, b2);
                                                cvs_axis_contract_f32(
                                                    lza + lzb, 0u, pcz,
                                                    Ez[lza][lzb], b2, b3);
                                                vloc[ci * ncb + cj] += vp * b3[0];
                                            }
                                        }
                                    }
                                }
                            } else {
                                for (uint32_t a = 0u; a < na; a++) {
                                    float za = atoms[4u * a + 3u];
                                    if (za == 0.0f) continue;
                                    float pcx = px - atoms[4u * a + 0u];
                                    float pcy = py - atoms[4u * a + 1u];
                                    float pcz = pz - atoms[4u * a + 2u];
                                    float tv = g * (pcx * pcx + pcy * pcy + pcz * pcz);
                                    float Fv[5], r0[5];
                                    cvs_boys_f32(ltot, tv, Fv);
                                    float pw = 1.0f, m2g = -2.0f * g;
                                    for (uint32_t mm = 0u; mm <= ltot; mm++) {
                                        r0[mm] = pw * Fv[mm];
                                        pw *= m2g;
                                    }
                                    float vp = -za * v_pref;
                                    for (uint32_t ci = 0u; ci < nca; ci++) {
                                        uint32_t lxa = k_cvs_lx[la][ci],
                                                 lya = k_cvs_ly[la][ci],
                                                 lza = k_cvs_lz[la][ci];
                                        for (uint32_t cj = 0u; cj < ncb; cj++) {
                                            uint32_t lxb = k_cvs_lx[lb][cj],
                                                     lyb = k_cvs_ly[lb][cj],
                                                     lzb = k_cvs_lz[lb][cj];
                                            float b1[5], b2[5], b3[1];
                                            cvs_axis_contract_f32(
                                                lxa + lxb, lya + lyb + lza + lzb,
                                                pcx, Ex[lxa][lxb], r0, b1);
                                            cvs_axis_contract_f32(
                                                lya + lyb, lza + lzb, pcy,
                                                Ey[lya][lyb], b1, b2);
                                            cvs_axis_contract_f32(
                                                lza + lzb, 0u, pcz,
                                                Ez[lza][lzb], b2, b3);
                                            vloc[ci * ncb + cj] += vp * b3[0];
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for (uint32_t ci = 0u; ci < nca; ci++) {
                        uint32_t mu = bfa0 + ci;
                        for (uint32_t cj = 0u; cj < ncb; cj++) {
                            uint32_t nu = bfb0 + cj;
                            if (sa == sb && nu < mu) continue;
                            uint32_t idx = ci * ncb + cj;
                            S[(size_t)mu * n + nu] = sloc[idx];
                            T[(size_t)mu * n + nu] = tloc[idx];
                            V[(size_t)mu * n + nu] = vloc[idx];
                            if (nu != mu) {
                                S[(size_t)nu * n + mu] = sloc[idx];
                                T[(size_t)nu * n + mu] = tloc[idx];
                                V[(size_t)nu * n + mu] = vloc[idx];
                            }
                        }
                    }
                }
            }
        });
}

// ---------------------------------------------------------------------------
// Apple Baseline 2 & 3/4: ERI & Direct Fock Build — 10-core vForce / GCD
// ---------------------------------------------------------------------------

static inline float cvs_eval_pair_eri_f32(const cvs_bfpair_f *pa,
                                          const cvs_bfpair_f *pb)
{
    const uint32_t tx = (uint32_t)pa->lx + (uint32_t)pb->lx;
    const uint32_t ty = (uint32_t)pa->ly + (uint32_t)pb->ly;
    const uint32_t tz = (uint32_t)pa->lz + (uint32_t)pb->lz;
    const uint32_t ltot = tx + ty + tz;
    float acc = 0.0f;
    for (uint32_t i = 0u; i < pa->np; i++) {
        const cvs_pprim_f *bi = &pa->pp[i];
        for (uint32_t j = 0u; j < pb->np; j++) {
            const cvs_pprim_f *kj = &pb->pp[j];
            const float gsum = bi->g + kj->g;
            const float rho = (bi->g * kj->g) / gsum;
            const float pqx = bi->px - kj->px;
            const float pqy = bi->py - kj->py;
            const float pqz = bi->pz - kj->pz;
            const float tv = rho * (pqx * pqx + pqy * pqy + pqz * pqz);
            const float pref = ((float)CVS_TWO_PI_5_2 /
                                (bi->g * kj->g * sqrtf(gsum))) *
                               (bi->cck * kj->cck);
            if (ltot == 0u) {
                float f0;
                cvs_boys_f32(0u, tv, &f0);
                acc += pref * f0;
            } else {
                float Fv[5], r0[5];
                cvs_boys_f32(ltot, tv, Fv);
                float pw = 1.0f, m2r = -2.0f * rho;
                for (uint32_t mm = 0u; mm <= ltot; mm++) {
                    r0[mm] = pw * Fv[mm];
                    pw *= m2r;
                }
                float Wx[5] = {0}, Wy[5] = {0}, Wz[5] = {0};
                for (uint32_t t = 0u; t <= pa->lx; t++)
                    for (uint32_t u = 0u; u <= pb->lx; u++)
                        Wx[t + u] +=
                            bi->Ex[t] * ((u & 1u) ? -1.0f : 1.0f) * kj->Ex[u];
                for (uint32_t t = 0u; t <= pa->ly; t++)
                    for (uint32_t u = 0u; u <= pb->ly; u++)
                        Wy[t + u] +=
                            bi->Ey[t] * ((u & 1u) ? -1.0f : 1.0f) * kj->Ey[u];
                for (uint32_t t = 0u; t <= pa->lz; t++)
                    for (uint32_t u = 0u; u <= pb->lz; u++)
                        Wz[t + u] +=
                            bi->Ez[t] * ((u & 1u) ? -1.0f : 1.0f) * kj->Ez[u];
                float b1[5], b2[5], b3[1];
                cvs_axis_contract_f32(tx, ty + tz, pqx, Wx, r0, b1);
                cvs_axis_contract_f32(ty, tz, pqy, Wy, b1, b2);
                cvs_axis_contract_f32(tz, 0u, pqz, Wz, b2, b3);
                acc += pref * b3[0];
            }
        }
    }
    return acc * (pa->ncart * pb->ncart);
}

static void base_build_pairs_f32(chem_vs_state *st, const float *sgeom,
                                 const uint32_t *smeta, const float *prims,
                                 int use_vforce)
{
    const uint32_t n = st->mol.basis.n_bf;
    const uint32_t *bf_sh = st->mol.bf_sh;
    const uint8_t *bf_cart = st->mol.bf_cart;
    cvs_bfpair_f *pairs = st->sc_pairs;
    float *vf_all = st->sc_vf;

    dispatch_apply(
        CVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t tid) {
            float *vf_buf = vf_all + tid * (CVS_VFORCE_CHUNK * 16u);
            for (uint32_t a = (uint32_t)tid; a < n; a += CVS_CPU_THREADS) {
                uint32_t base = a * n - (a * (a - 1u)) / 2u;
                uint32_t sa = bf_sh[a], ca = bf_cart[a];
                uint32_t la = smeta[4u * sa + 0u], pa0 = smeta[4u * sa + 1u],
                         npa = smeta[4u * sa + 2u];
                uint32_t lxa = k_cvs_lx[la][ca], lya = k_cvs_ly[la][ca],
                         lza = k_cvs_lz[la][ca];
                float ax = sgeom[4u * sa + 0u], ay = sgeom[4u * sa + 1u],
                      az = sgeom[4u * sa + 2u];
                for (uint32_t b = a; b < n; b++) {
                    cvs_bfpair_f *out = &pairs[base + (b - a)];
                    uint32_t sb = bf_sh[b], cb = bf_cart[b];
                    uint32_t lb = smeta[4u * sb + 0u], pb0 = smeta[4u * sb + 1u],
                             npb = smeta[4u * sb + 2u];
                    uint32_t lxb = k_cvs_lx[lb][cb], lyb = k_cvs_ly[lb][cb],
                             lzb = k_cvs_lz[lb][cb];
                    out->a = (uint16_t)a;
                    out->b = (uint16_t)b;
                    out->lx = (uint8_t)(lxa + lxb);
                    out->ly = (uint8_t)(lya + lyb);
                    out->lz = (uint8_t)(lza + lzb);
                    out->ncart = 1.0f;
                    float bx = sgeom[4u * sb + 0u], by = sgeom[4u * sb + 1u],
                          bz = sgeom[4u * sb + 2u];
                    float ab2 = (ax - bx) * (ax - bx) + (ay - by) * (ay - by) +
                                (az - bz) * (az - bz);
                    float ex_in[9], ex_out[9];
                    int kcnt = (int)(npa * npb);
                    if (use_vforce) {
                        uint32_t kk = 0u;
                        for (uint32_t ip = 0u; ip < npa; ip++) {
                            float al = prims[2u * (pa0 + ip)];
                            for (uint32_t jp = 0u; jp < npb; jp++) {
                                float be = prims[2u * (pb0 + jp)];
                                ex_in[kk++] = -(al * be / (al + be)) * ab2;
                            }
                        }
                        vvexpf(ex_out, ex_in, &kcnt);
                    }
                    (void)vf_buf;
                    uint32_t cnt = 0u, kk = 0u;
                    for (uint32_t ip = 0u; ip < npa; ip++) {
                        float al = prims[2u * (pa0 + ip)];
                        float cap = prims[2u * (pa0 + ip) + 1u];
                        for (uint32_t jp = 0u; jp < npb; jp++, kk++) {
                            float be = prims[2u * (pb0 + jp)];
                            float cbp = prims[2u * (pb0 + jp) + 1u];
                            float g = al + be;
                            float inv_g = 1.0f / g;
                            float mr2 = (al * be * inv_g) * ab2;
                            if (mr2 > 28.0f) continue;
                            float kab = use_vforce ? ex_out[kk] : expf(-mr2);
                            float cck = cap * cbp * kab;
                            if (cck == 0.0f) continue;
                            cvs_pprim_f *d = &out->pp[cnt++];
                            d->g = g;
                            d->px = (al * ax + be * bx) * inv_g;
                            d->py = (al * ay + be * by) * inv_g;
                            d->pz = (al * az + be * bz) * inv_g;
                            d->cck = cck;
                            float E[3][3][5];
                            cvs_hermite_e1d_f32(lxa, lxb, d->px - ax,
                                                d->px - bx, 0.5f * inv_g, E);
                            for (uint32_t t = 0u; t <= out->lx; t++)
                                d->Ex[t] = E[lxa][lxb][t];
                            cvs_hermite_e1d_f32(lya, lyb, d->py - ay,
                                                d->py - by, 0.5f * inv_g, E);
                            for (uint32_t t = 0u; t <= out->ly; t++)
                                d->Ey[t] = E[lya][lyb][t];
                            cvs_hermite_e1d_f32(lza, lzb, d->pz - az,
                                                d->pz - bz, 0.5f * inv_g, E);
                            for (uint32_t t = 0u; t <= out->lz; t++)
                                d->Ez[t] = E[lza][lzb][t];
                        }
                    }
                    out->np = (uint8_t)cnt;
                    float dg = cvs_eval_pair_eri_f32(out, out);
                    out->q_bound = dg > 0.0f ? sqrtf(dg) : 0.0f;
                }
            }
        });
}

static void base_eri_cpu(chem_vs_state *st, int use_vforce)
{
    const uint32_t n = st->mol.basis.n_bf;
    const uint32_t nq = st->erip.n_quartets;
    const float stol = st->erip.schwarz_tol;
    base_build_pairs_f32(st, st->b_sgeom, st->b_smeta, st->b_prims, use_vforce);
    // Map (a, b) -> upper-triangle index
    uint32_t idx = 0u;
    for (uint32_t a = 0u; a < n; a++) {
        for (uint32_t b = a; b < n; b++) {
            st->sc_sym_map[(size_t)a * n + b] = idx;
            st->sc_sym_map[(size_t)b * n + a] = idx;
            idx++;
        }
    }
    const cvs_bfpair_f *pairs = st->sc_pairs;
    const uint32_t *pmap = st->sc_sym_map;
    const uint32_t *qs = st->b_quartets;
    float *out = st->b_eri_out;

    dispatch_apply(
        CVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t tid) {
            const uint32_t lo = (uint32_t)(((uint64_t)nq * tid) / CVS_CPU_THREADS);
            const uint32_t hi =
                (uint32_t)(((uint64_t)nq * (tid + 1u)) / CVS_CPU_THREADS);
            for (uint32_t q = lo; q < hi; q++) {
                uint32_t a = qs[4u * q + 0u], b = qs[4u * q + 1u],
                         c = qs[4u * q + 2u], d = qs[4u * q + 3u];
                const cvs_bfpair_f *pab = &pairs[pmap[(size_t)a * n + b]];
                const cvs_bfpair_f *pcd = &pairs[pmap[(size_t)c * n + d]];
                if (stol > 0.0f && pab->q_bound * pcd->q_bound < stol) {
                    out[q] = 0.0f;
                } else {
                    out[q] = cvs_eval_pair_eri_f32(pab, pcd);
                }
            }
        });
}

static uint32_t base_fock_compact(chem_vs_state *st, float stol)
{
    const uint32_t n = st->mol.basis.n_bf;
    const uint32_t n_up = (n * (n + 1u)) / 2u;
    const cvs_bfpair_f *pairs = st->sc_pairs;
    float qmax = 0.0f;
    for (uint32_t i = 0u; i < n_up; i++)
        if (pairs[i].q_bound > qmax) qmax = pairs[i].q_bound;
    const float pcut = (qmax > 0.0f && stol > 0.0f) ? (stol / qmax) : 0.0f;
    for (size_t i = 0u; i < (size_t)n * n; i++) st->sc_sym_map[i] = UINT32_MAX;
    memset(st->sc_roff, 0, ((size_t)n + 1u) * sizeof(uint32_t));
    uint32_t n_sym = 0u;
    for (uint32_t i = 0u; i < n_up; i++) {
        if (pairs[i].q_bound >= pcut && pairs[i].q_bound > 0.0f) {
            uint32_t a = pairs[i].a, b = pairs[i].b;
            st->sc_sym_map[(size_t)a * n + b] = i;
            st->sc_sym_map[(size_t)b * n + a] = i;
            st->sc_sym_list[n_sym++] = i;
            st->sc_roff[a + 1u]++;
            if (b != a) st->sc_roff[b + 1u]++;
        }
    }
    for (uint32_t i = 0u; i < n; i++) st->sc_roff[i + 1u] += st->sc_roff[i];
    memcpy(st->sc_rcur, st->sc_roff, n * sizeof(uint32_t));
    for (uint32_t k = 0u; k < n_sym; k++) {
        uint32_t i = st->sc_sym_list[k];
        uint32_t a = pairs[i].a, b = pairs[i].b;
        uint32_t p1 = st->sc_rcur[a]++;
        st->sc_rnbr[p1] = b;
        st->sc_rpidx[p1] = i;
        if (b != a) {
            uint32_t p2 = st->sc_rcur[b]++;
            st->sc_rnbr[p2] = a;
            st->sc_rpidx[p2] = i;
        }
    }
    return n_sym;
}

static void base_fock_eval_cpu(chem_vs_state *st, uint32_t n_sym,
                               const float *P, float *J_out, float *K_out,
                               float stol)
{
    const uint32_t n = st->mol.basis.n_bf;
    const cvs_bfpair_f *pairs = st->sc_pairs;
    const uint32_t *smap = st->sc_sym_map;
    const uint32_t *slist = st->sc_sym_list;
    const uint32_t *roff = st->sc_roff;
    const uint32_t *rnbr = st->sc_rnbr;
    const uint32_t *rpidx = st->sc_rpidx;
    float *psym = st->sc_psym;
    for (uint32_t k = 0u; k < n_sym; k++) {
        uint32_t i = slist[k];
        uint32_t a = pairs[i].a, b = pairs[i].b;
        psym[k] = (a == b) ? P[(size_t)a * n + b]
                           : (P[(size_t)a * n + b] + P[(size_t)b * n + a]);
    }
    dispatch_apply(
        CVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t tid) {
            for (uint32_t mu = (uint32_t)tid; mu < n; mu += CVS_CPU_THREADS) {
                for (uint32_t nu = mu; nu < n; nu++) {
                    float jv = 0.0f, kv = 0.0f;
                    uint32_t bi = smap[(size_t)mu * n + nu];
                    if (bi != UINT32_MAX) {
                        const cvs_bfpair_f *pab = &pairs[bi];
                        for (uint32_t ki = 0u; ki < n_sym; ki++) {
                            float pv = psym[ki];
                            if (pv == 0.0f) continue;
                            const cvs_bfpair_f *pcd = &pairs[slist[ki]];
                            float qp = pab->q_bound * pcd->q_bound;
                            if (stol > 0.0f && (qp < stol || qp * fabsf(pv) < stol))
                                continue;
                            jv += pv * cvs_eval_pair_eri_f32(pab, pcd);
                        }
                    }
                    uint32_t rbm = roff[mu], rem = roff[mu + 1u];
                    uint32_t rbn = roff[nu], ren = roff[nu + 1u];
                    for (uint32_t ia = rbm; ia < rem; ia++) {
                        const cvs_bfpair_f *pml = &pairs[rpidx[ia]];
                        uint32_t lam = rnbr[ia];
                        for (uint32_t ib = rbn; ib < ren; ib++) {
                            float pv = P[(size_t)lam * n + rnbr[ib]];
                            if (pv == 0.0f) continue;
                            const cvs_bfpair_f *pns = &pairs[rpidx[ib]];
                            float qp = pml->q_bound * pns->q_bound;
                            if (stol > 0.0f && (qp < stol || qp * fabsf(pv) < stol))
                                continue;
                            kv += pv * cvs_eval_pair_eri_f32(pml, pns);
                        }
                    }
                    J_out[(size_t)mu * n + nu] = jv;
                    K_out[(size_t)mu * n + nu] = kv;
                    if (nu != mu) {
                        J_out[(size_t)nu * n + mu] = jv;
                        K_out[(size_t)nu * n + mu] = kv;
                    }
                }
            }
        });
}

static void base_fock_cpu(chem_vs_state *st, int use_vforce)
{
    base_build_pairs_f32(st, st->b_sgeom, st->b_smeta, st->b_prims, use_vforce);
    uint32_t n_sym = base_fock_compact(st, st->fp.schwarz_tol);
    base_fock_eval_cpu(st, n_sym, st->b_dens_in, st->b_j_out, st->b_k_out,
                       st->fp.schwarz_tol);
}

// ---------------------------------------------------------------------------
// Apple Baseline 5: End-to-End RHF-SCF + Pulay DIIS
// ($NEWLAPACK ssyevd_ + cblas_sgemm OR MPSMatrixMultiplication + 10-core GCD)
// ---------------------------------------------------------------------------

static bm_status base_scf_matmul(chem_vs_state *st, const float *A,
                                 const float *B, float *C, int trans_b,
                                 int use_mps)
{
    const uint32_t n = st->mol.basis.n_bf;
    if (!use_mps) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans,
                    trans_b ? CblasTrans : CblasNoTrans, (int)n, (int)n, (int)n,
                    1.0f, A, (int)n, B, (int)n, 0.0f, C, (int)n);
        return BM_OK;
    }
    const size_t mb = (size_t)n * n * sizeof(float);
    memcpy(st->mps_A.contents, A, mb);
    memcpy(st->mps_B.contents, B, mb);
    MPSMatrixDescriptor *md =
        [MPSMatrixDescriptor matrixDescriptorWithRows:n
                                              columns:n
                                             rowBytes:n * 4u
                                             dataType:MPSDataTypeFloat32];
    MPSMatrix *ma = [[MPSMatrix alloc] initWithBuffer:st->mps_A descriptor:md];
    MPSMatrix *mbm = [[MPSMatrix alloc] initWithBuffer:st->mps_B descriptor:md];
    MPSMatrix *mc = [[MPSMatrix alloc] initWithBuffer:st->mps_C descriptor:md];
    MPSCommandBuffer *mcb =
        [MPSCommandBuffer commandBufferFromCommandQueue:g_cvs_q];
    if (!ma || !mbm || !mc || !mcb) return BM_ERR_METAL;
    MPSMatrixMultiplication *mm = trans_b ? st->mps_mm_nt : st->mps_mm_nn;
    [mm encodeToCommandBuffer:mcb leftMatrix:ma rightMatrix:mbm resultMatrix:mc];
    bm_status ws = cvs_wait_mps_cb(mcb);
    if (ws != BM_OK) return ws;
    memcpy(C, st->mps_C.contents, mb);
    return BM_OK;
}

static bm_status base_rhf_scf(chem_vs_state *st, int use_vforce, int use_mps)
{
    const uint32_t n = st->mol.basis.n_bf;
    const size_t nn = (size_t)n * n;
    const uint32_t n_occ = st->scfp.n_electrons / 2u;
    const uint32_t diis_cap = st->scfp.diis_max;
    const float e_tol = st->scfp.energy_tol;
    const float c_tol = st->scfp.comm_tol;
    const float s_tol = st->scfp.schwarz_tol;
    __LAPACK_int ln = (__LAPACK_int)n;
    __LAPACK_int linfo = 0;

    // Nuclear repulsion
    double e_nuc = 0.0;
    for (uint32_t a = 0u; a < st->mol.basis.n_atoms; a++) {
        double qa = (double)st->b_atoms[4u * a + 3u];
        for (uint32_t c = a + 1u; c < st->mol.basis.n_atoms; c++) {
            double qc = (double)st->b_atoms[4u * c + 3u];
            double dx = (double)st->b_atoms[4u * a + 0u] - (double)st->b_atoms[4u * c + 0u];
            double dy = (double)st->b_atoms[4u * a + 1u] - (double)st->b_atoms[4u * c + 1u];
            double dz = (double)st->b_atoms[4u * a + 2u] - (double)st->b_atoms[4u * c + 2u];
            e_nuc += (qa * qc) / sqrt(dx * dx + dy * dy + dz * dz);
        }
    }

    // 1. 1e integrals + Hcore
    base_one_electron_cpu(st, st->b_atoms, st->b_sgeom, st->b_smeta, st->b_prims,
                          st->sc_S, st->sc_T, st->sc_V, use_vforce);
    vDSP_vadd(st->sc_T, 1, st->sc_V, 1, st->sc_H, 1, (vDSP_Length)nn);

    // 2. Lowdin X = S^(-1/2) via Apple $NEWLAPACK ssyevd_
    memcpy(st->sc_U, st->sc_S, nn * sizeof(float));
    ssyevd_("V", "L", &ln, st->sc_U, &ln, st->b_eps_out, st->sc_swork,
            &st->sc_lwork, st->sc_iwork, &st->sc_liwork, &linfo);
    if (linfo != 0) return BM_ERR_GPU;
    for (uint32_t k = 0u; k < n; k++) {
        float isq = 1.0f / sqrtf(st->b_eps_out[k]);
        for (uint32_t i = 0u; i < n; i++)
            st->sc_Us[(size_t)k * n + i] = st->sc_U[(size_t)k * n + i] * isq;
    }
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)n, (int)n, (int)n,
                1.0f, st->sc_Us, (int)n, st->sc_U, (int)n, 0.0f, st->sc_X,
                (int)n);

    // 3. Precompute Schwarz pair table once
    base_build_pairs_f32(st, st->b_sgeom, st->b_smeta, st->b_prims, use_vforce);
    uint32_t n_sym = base_fock_compact(st, s_tol);

    // 4. Core Hamiltonian guess
    bm_status ms = base_scf_matmul(st, st->sc_H, st->sc_X, st->sc_W1, 0, use_mps);
    if (ms != BM_OK) return ms;
    ms = base_scf_matmul(st, st->sc_X, st->sc_W1, st->sc_W2, 0, use_mps);
    if (ms != BM_OK) return ms;
    for (uint32_t i = 0u; i < n; i++)
        for (uint32_t j = i + 1u; j < n; j++) {
            float a = 0.5f * (st->sc_W2[(size_t)i * n + j] +
                              st->sc_W2[(size_t)j * n + i]);
            st->sc_W2[(size_t)i * n + j] = a;
            st->sc_W2[(size_t)j * n + i] = a;
        }
    ssyevd_("V", "L", &ln, st->sc_W2, &ln, st->b_eps_out, st->sc_swork,
            &st->sc_lwork, st->sc_iwork, &st->sc_liwork, &linfo);
    if (linfo != 0) return BM_ERR_GPU;
    ms = base_scf_matmul(st, st->sc_X, st->sc_W2, st->b_c_out, 1, use_mps);
    if (ms != BM_OK) return ms;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n, (int)n,
                (int)n_occ, 2.0f, st->b_c_out, (int)n, st->b_c_out, (int)n,
                0.0f, st->b_p_out, (int)n);

    // 5. SCF + Pulay DIIS loop
    double e_elec = 0.0, e_prev = 0.0;
    uint32_t dcnt = 0u, dhead = 0u;
    for (uint32_t it = 0u; it < st->scfp.max_iter; it++) {
        base_fock_eval_cpu(st, n_sym, st->b_p_out, st->sc_J, st->sc_K, s_tol);
        double ee = 0.0;
        for (size_t i = 0u; i < nn; i++) {
            float fv = st->sc_H[i] + st->sc_J[i] - 0.5f * st->sc_K[i];
            st->b_f_out[i] = fv;
            ee += (double)st->b_p_out[i] * ((double)st->sc_H[i] + (double)fv);
        }
        e_elec = 0.5 * ee;

        ms = base_scf_matmul(st, st->b_f_out, st->b_p_out, st->sc_W1, 0, use_mps);
        if (ms != BM_OK) return ms;
        ms = base_scf_matmul(st, st->sc_W1, st->sc_S, st->sc_W2, 0, use_mps);
        if (ms != BM_OK) return ms;
        double c2 = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = 0u; j < n; j++) {
                float r = st->sc_W2[(size_t)i * n + j] -
                          st->sc_W2[(size_t)j * n + i];
                st->sc_Rao[(size_t)i * n + j] = r;
                c2 += (double)r * (double)r;
            }
        }
        double cnorm = sqrt(c2);
        if (it > 0u && cnorm <= (double)c_tol &&
            fabs(e_elec - e_prev) <= (double)e_tol) {
            // Final converged eigensolve
            ms = base_scf_matmul(st, st->b_f_out, st->sc_X, st->sc_W1, 0, use_mps);
            if (ms != BM_OK) return ms;
            ms = base_scf_matmul(st, st->sc_X, st->sc_W1, st->sc_W2, 0, use_mps);
            if (ms != BM_OK) return ms;
            ssyevd_("V", "L", &ln, st->sc_W2, &ln, st->b_eps_out, st->sc_swork,
                    &st->sc_lwork, st->sc_iwork, &st->sc_liwork, &linfo);
            if (linfo != 0) return BM_ERR_GPU;
            ms = base_scf_matmul(st, st->sc_X, st->sc_W2, st->b_c_out, 1, use_mps);
            if (ms != BM_OK) return ms;
            break;
        }
        e_prev = e_elec;

        // DIIS
        ms = base_scf_matmul(st, st->sc_Rao, st->sc_X, st->sc_W1, 0, use_mps);
        if (ms != BM_OK) return ms;
        ms = base_scf_matmul(st, st->sc_X, st->sc_W1, st->sc_W2, 0, use_mps);
        if (ms != BM_OK) return ms;
        memcpy(st->sc_dF + (size_t)dhead * nn, st->b_f_out, nn * sizeof(float));
        memcpy(st->sc_dE + (size_t)dhead * nn, st->sc_W2, nn * sizeof(float));
        dhead = (dhead + 1u) % diis_cap;
        if (dcnt < diis_cap) dcnt++;

        int diis_ok = 0;
        double coef[12] = {0};
        if (dcnt >= 2u) {
            uint32_t dim = dcnt + 1u;
            double B[13 * 13] = {0}, rhs[13] = {0};
            for (uint32_t i = 0u; i < dcnt; i++) {
                for (uint32_t j = i; j < dcnt; j++) {
                    double v = (double)cblas_sdot((int)nn,
                                                  st->sc_dE + (size_t)i * nn, 1,
                                                  st->sc_dE + (size_t)j * nn, 1);
                    B[i * dim + j] = v;
                    B[j * dim + i] = v;
                }
                B[i * dim + dcnt] = -1.0;
                B[dcnt * dim + i] = -1.0;
            }
            rhs[dcnt] = -1.0;
            diis_ok = 1;
            for (uint32_t k = 0u; k < dim; k++) {
                uint32_t piv = k;
                double mx = fabs(B[k * dim + k]);
                for (uint32_t r = k + 1u; r < dim; r++) {
                    double av = fabs(B[r * dim + k]);
                    if (av > mx) { mx = av; piv = r; }
                }
                if (!isfinite(mx) || mx < 1.0e-22) { diis_ok = 0; break; }
                if (piv != k) {
                    for (uint32_t j = k; j < dim; j++) {
                        double t = B[k * dim + j];
                        B[k * dim + j] = B[piv * dim + j];
                        B[piv * dim + j] = t;
                    }
                    double tr = rhs[k]; rhs[k] = rhs[piv]; rhs[piv] = tr;
                }
                for (uint32_t r = k + 1u; r < dim; r++) {
                    double f = B[r * dim + k] / B[k * dim + k];
                    for (uint32_t j = k + 1u; j < dim; j++)
                        B[r * dim + j] -= f * B[k * dim + j];
                    rhs[r] -= f * rhs[k];
                }
            }
            double sol[13] = {0};
            if (diis_ok) {
                for (int i = (int)dim - 1; i >= 0; i--) {
                    double s = rhs[i];
                    for (uint32_t j = (uint32_t)i + 1u; j < dim; j++)
                        s -= B[(uint32_t)i * dim + j] * sol[j];
                    sol[i] = s / B[(uint32_t)i * dim + (uint32_t)i];
                    if (!isfinite(sol[i])) { diis_ok = 0; break; }
                }
            }
            if (diis_ok) {
                double cs = 0.0;
                for (uint32_t i = 0u; i < dcnt; i++) {
                    coef[i] = sol[i];
                    cs += sol[i];
                    if (fabs(sol[i]) > 1e3) diis_ok = 0;
                }
                if (fabs(cs - 1.0) > 1e-2) diis_ok = 0;
            }
        }
        if (diis_ok) {
            memset(st->sc_Fuse, 0, nn * sizeof(float));
            for (uint32_t i = 0u; i < dcnt; i++) {
                cblas_saxpy((int)nn, (float)coef[i], st->sc_dF + (size_t)i * nn,
                            1, st->sc_Fuse, 1);
            }
        } else {
            memcpy(st->sc_Fuse, st->b_f_out, nn * sizeof(float));
        }

        ms = base_scf_matmul(st, st->sc_Fuse, st->sc_X, st->sc_W1, 0, use_mps);
        if (ms != BM_OK) return ms;
        ms = base_scf_matmul(st, st->sc_X, st->sc_W1, st->sc_W2, 0, use_mps);
        if (ms != BM_OK) return ms;
        for (uint32_t i = 0u; i < n; i++)
            for (uint32_t j = i + 1u; j < n; j++) {
                float a = 0.5f * (st->sc_W2[(size_t)i * n + j] +
                                  st->sc_W2[(size_t)j * n + i]);
                st->sc_W2[(size_t)i * n + j] = a;
                st->sc_W2[(size_t)j * n + i] = a;
            }
        ssyevd_("V", "L", &ln, st->sc_W2, &ln, st->b_eps_out, st->sc_swork,
                &st->sc_lwork, st->sc_iwork, &st->sc_liwork, &linfo);
        if (linfo != 0) return BM_ERR_GPU;
        ms = base_scf_matmul(st, st->sc_X, st->sc_W2, st->b_c_out, 1, use_mps);
        if (ms != BM_OK) return ms;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n, (int)n,
                    (int)n_occ, 2.0f, st->b_c_out, (int)n, st->b_c_out, (int)n,
                    0.0f, st->b_p_out, (int)n);
    }
    st->b_en_out[0] = (float)(e_elec + e_nuc);
    st->b_en_out[1] = (float)e_elec;
    st->b_en_out[2] = (float)e_nuc;
    st->b_en_out[3] = 0.0f;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Apple Baseline 6: DFT PBE GGA XC — Accelerate cblas_sgemm + vForce / GCD
// ---------------------------------------------------------------------------

static void base_dft_pbe_cpu(chem_vs_state *st, int use_vforce)
{
    const uint32_t n = st->mol.basis.n_bf;
    const uint32_t ns = st->mol.basis.n_shells;
    const uint32_t ng = st->dftp.n_grid;
    const float rho_tol = st->dftp.rho_tol;
    const float *grid = st->b_grid;
    const float *sgeom = st->b_sgeom;
    const uint32_t *smeta = st->b_smeta;
    const float *prims = st->b_prims;
    const float *P = st->b_dens_in;

    float *Phi = st->sc_phi;
    float *dPx = st->sc_dpx;
    float *dPy = st->sc_dpy;
    float *dPz = st->sc_dpz;
    float *U = st->sc_U_dft;
    float *W = st->sc_W_dft;
    float *M = st->sc_M_dft;
    float *vf_all = st->sc_dft_vf;

    memset(M, 0, (size_t)n * n * sizeof(float));
    double tot_exc = 0.0, tot_ne = 0.0;

    for (uint32_t g0 = 0u; g0 < ng; g0 += CVS_DFT_CHUNK) {
        const uint32_t bc = (ng - g0 > CVS_DFT_CHUNK) ? CVS_DFT_CHUNK : (ng - g0);

        // 1. Evaluate Phi, dPx, dPy, dPz [bc, n] on 10 cores (+ optional vForce)
        dispatch_apply(
            CVS_CPU_THREADS,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
                const uint32_t lo = (uint32_t)(((uint64_t)bc * tid) / CVS_CPU_THREADS);
                const uint32_t hi =
                    (uint32_t)(((uint64_t)bc * (tid + 1u)) / CVS_CPU_THREADS);
                float *tbuf = vf_all + tid * (CVS_DFT_CHUNK * 4u);
                for (uint32_t s = 0u; s < ns; s++) {
                    const uint32_t L = smeta[4u * s + 0u];
                    const uint32_t p0 = smeta[4u * s + 1u];
                    const uint32_t np = smeta[4u * s + 2u];
                    const uint32_t bf0 = smeta[4u * s + 3u];
                    const float sx = sgeom[4u * s + 0u],
                                sy = sgeom[4u * s + 1u],
                                sz = sgeom[4u * s + 2u];
                    const uint32_t cnt = hi - lo;
                    if (cnt == 0u) continue;
                    if (use_vforce) {
                        float *rad = tbuf;
                        float *drad = tbuf + cnt;
                        float *arg = tbuf + 2u * cnt;
                        float *ev = tbuf + 3u * cnt;
                        memset(rad, 0, cnt * sizeof(float));
                        memset(drad, 0, cnt * sizeof(float));
                        int icnt = (int)cnt;
                        for (uint32_t k = 0u; k < np; k++) {
                            float a = prims[2u * (p0 + k)];
                            float c = prims[2u * (p0 + k) + 1u];
                            float ma = -a, m2a = -2.0f * a;
                            for (uint32_t i = 0u; i < cnt; i++) {
                                uint32_t g = g0 + lo + i;
                                float dx = grid[4u * g + 0u] - sx;
                                float dy = grid[4u * g + 1u] - sy;
                                float dz = grid[4u * g + 2u] - sz;
                                arg[i] = ma * (dx * dx + dy * dy + dz * dz);
                            }
                            vvexpf(ev, arg, &icnt);
                            for (uint32_t i = 0u; i < cnt; i++) {
                                float e = c * ev[i];
                                rad[i] += e;
                                drad[i] += m2a * e;
                            }
                        }
                        for (uint32_t i = 0u; i < cnt; i++) {
                            uint32_t row = lo + i;
                            uint32_t g = g0 + row;
                            float dx = grid[4u * g + 0u] - sx;
                            float dy = grid[4u * g + 1u] - sy;
                            float dz = grid[4u * g + 2u] - sz;
                            float rv = rad[i], drv = drad[i];
                            size_t off = (size_t)row * n + bf0;
                            if (L == 0u) {
                                Phi[off] = rv;
                                dPx[off] = drv * dx;
                                dPy[off] = drv * dy;
                                dPz[off] = drv * dz;
                            } else {
                                Phi[off + 0u] = dx * rv;
                                Phi[off + 1u] = dy * rv;
                                Phi[off + 2u] = dz * rv;
                                dPx[off + 0u] = rv + dx * dx * drv;
                                dPy[off + 0u] = dx * dy * drv;
                                dPz[off + 0u] = dx * dz * drv;
                                dPx[off + 1u] = dy * dx * drv;
                                dPy[off + 1u] = rv + dy * dy * drv;
                                dPz[off + 1u] = dy * dz * drv;
                                dPx[off + 2u] = dz * dx * drv;
                                dPy[off + 2u] = dz * dy * drv;
                                dPz[off + 2u] = rv + dz * dz * drv;
                            }
                        }
                    } else {
                        for (uint32_t row = lo; row < hi; row++) {
                            uint32_t g = g0 + row;
                            float dx = grid[4u * g + 0u] - sx;
                            float dy = grid[4u * g + 1u] - sy;
                            float dz = grid[4u * g + 2u] - sz;
                            float r2 = dx * dx + dy * dy + dz * dz;
                            float rv = 0.0f, drv = 0.0f;
                            for (uint32_t k = 0u; k < np; k++) {
                                float a = prims[2u * (p0 + k)];
                                float c = prims[2u * (p0 + k) + 1u];
                                float e = c * expf(-a * r2);
                                rv += e;
                                drv += (-2.0f * a) * e;
                            }
                            size_t off = (size_t)row * n + bf0;
                            if (L == 0u) {
                                Phi[off] = rv;
                                dPx[off] = drv * dx;
                                dPy[off] = drv * dy;
                                dPz[off] = drv * dz;
                            } else {
                                Phi[off + 0u] = dx * rv;
                                Phi[off + 1u] = dy * rv;
                                Phi[off + 2u] = dz * rv;
                                dPx[off + 0u] = rv + dx * dx * drv;
                                dPy[off + 0u] = dx * dy * drv;
                                dPz[off + 0u] = dx * dz * drv;
                                dPx[off + 1u] = dy * dx * drv;
                                dPy[off + 1u] = rv + dy * dy * drv;
                                dPz[off + 1u] = dy * dz * drv;
                                dPx[off + 2u] = dz * dx * drv;
                                dPy[off + 2u] = dz * dy * drv;
                                dPz[off + 2u] = rv + dz * dz * drv;
                            }
                        }
                    }
                }
            });

        // 2. U = Phi * P using Apple Accelerate AMX/SME cblas_sgemm
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)bc, (int)n,
                    (int)n, 1.0f, Phi, (int)n, P, (int)n, 0.0f, U, (int)n);

        // 3. Density, gradient, PBE GGA XC, and weighted basis W [bc, n]
        double t_exc[CVS_CPU_THREADS] = {0};
        double t_ne[CVS_CPU_THREADS] = {0};
        double *te_p = t_exc, *tn_p = t_ne;
        dispatch_apply(
            CVS_CPU_THREADS,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
                const uint32_t lo = (uint32_t)(((uint64_t)bc * tid) / CVS_CPU_THREADS);
                const uint32_t hi =
                    (uint32_t)(((uint64_t)bc * (tid + 1u)) / CVS_CPU_THREADS);
                double le = 0.0, lne = 0.0;
                for (uint32_t row = lo; row < hi; row++) {
                    uint32_t g = g0 + row;
                    float wg = grid[4u * g + 3u];
                    const float *ph = Phi + (size_t)row * n;
                    const float *ux = U + (size_t)row * n;
                    const float *px = dPx + (size_t)row * n;
                    const float *py = dPy + (size_t)row * n;
                    const float *pz = dPz + (size_t)row * n;
                    float *wr = W + (size_t)row * n;
                    float rho = 0.0f, grx = 0.0f, gry = 0.0f, grz = 0.0f;
                    vDSP_dotpr(ph, 1, ux, 1, &rho, (vDSP_Length)n);
                    if (wg == 0.0f || rho <= rho_tol) {
                        memset(wr, 0, n * sizeof(float));
                        continue;
                    }
                    vDSP_dotpr(px, 1, ux, 1, &grx, (vDSP_Length)n);
                    vDSP_dotpr(py, 1, ux, 1, &gry, (vDSP_Length)n);
                    vDSP_dotpr(pz, 1, ux, 1, &grz, (vDSP_Length)n);
                    grx *= 2.0f;
                    gry *= 2.0f;
                    grz *= 2.0f;
                    double gam = (double)grx * grx + (double)gry * gry +
                                 (double)grz * grz;
                    double ex = 0.0, vr = 0.0, vg = 0.0;
                    cvs_pbe_f64((double)rho, gam, &ex, &vr, &vg);
                    le += (double)wg * (double)rho * ex;
                    lne += (double)wg * (double)rho;
                    float cr = 0.5f * wg * (float)vr;
                    float cgx = 2.0f * wg * (float)vg * grx;
                    float cgy = 2.0f * wg * (float)vg * gry;
                    float cgz = 2.0f * wg * (float)vg * grz;
                    for (uint32_t j = 0u; j < n; j++) {
                        wr[j] = cr * ph[j] + cgx * px[j] + cgy * py[j] +
                                cgz * pz[j];
                    }
                }
                te_p[tid] = le;
                tn_p[tid] = lne;
            });
        for (uint32_t t = 0u; t < CVS_CPU_THREADS; t++) {
            tot_exc += t_exc[t];
            tot_ne += t_ne[t];
        }

        // 4. Accumulate M += W^T * Phi using Apple Accelerate AMX/SME cblas_sgemm
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)n, (int)n,
                    (int)bc, 1.0f, W, (int)n, Phi, (int)n, 1.0f, M, (int)n);
    }

    // Symmetrize V^xc = M + M^T
    for (uint32_t i = 0u; i < n; i++) {
        st->b_vxc_out[(size_t)i * n + i] = 2.0f * M[(size_t)i * n + i];
        for (uint32_t j = i + 1u; j < n; j++) {
            float s = M[(size_t)i * n + j] + M[(size_t)j * n + i];
            st->b_vxc_out[(size_t)i * n + j] = s;
            st->b_vxc_out[(size_t)j * n + i] = s;
        }
    }
    st->b_exc_out[0] = (float)tot_exc;
    st->b_exc_out[1] = (float)tot_ne;
}

// ---------------------------------------------------------------------------
// Real Apple MPSGraph Baselines (L1 / L0 / exL1 / exL0 + Shared-Event Spin)
// ---------------------------------------------------------------------------

// Exact MPSGraph Boys F_0..F_mmax(T) for mmax <= 4 (Taylor k=0..11 for T < 2.0,
// exact erf/sqrt + upward recurrence for T >= 2.0 -> < 3e-7 error everywhere).
static void cvs_mpsg_boys(MPSGraph *g, MPSGraphTensor *T, uint32_t mmax,
                          __strong MPSGraphTensor *F_out[5])
{
    MPSGraphTensor *c_two = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_half = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_one = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_sqrtpi2 =
        [g constantWithScalar:0.8862269254527580 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_thr = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];

    MPSGraphTensor *is_small = [g lessThanWithPrimaryTensor:T
                                            secondaryTensor:c_thr
                                                       name:nil];
    MPSGraphTensor *T_safe = [g maximumWithPrimaryTensor:T
                                         secondaryTensor:c_thr
                                                    name:nil];
    MPSGraphTensor *sqT = [g squareRootWithTensor:T_safe name:nil];
    MPSGraphTensor *erfT = [g erfWithTensor:sqT name:nil];
    MPSGraphTensor *negT = [g negativeWithTensor:T_safe name:nil];
    MPSGraphTensor *emt = [g exponentWithTensor:negT name:nil];
    MPSGraphTensor *inv2T = [g divisionWithPrimaryTensor:c_half
                                         secondaryTensor:T_safe
                                                    name:nil];

    // Large-T branch via exact upward recurrence
    MPSGraphTensor *Fl[5];
    Fl[0] = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_sqrtpi2
                                                            secondaryTensor:erfT
                                                                       name:nil]
                         secondaryTensor:sqT
                                    name:nil];
    for (uint32_t m = 0u; m < mmax; m++) {
        MPSGraphTensor *cm = [g constantWithScalar:(double)(2u * m + 1u)
                                          dataType:MPSDataTypeFloat32];
        MPSGraphTensor *num = [g subtractionWithPrimaryTensor:
                                     [g multiplicationWithPrimaryTensor:cm
                                                        secondaryTensor:Fl[m]
                                                                   name:nil]
                                              secondaryTensor:emt
                                                         name:nil];
        Fl[m + 1u] = [g multiplicationWithPrimaryTensor:num
                                        secondaryTensor:inv2T
                                                   name:nil];
    }

    // Small-T branch via Horner Taylor series (-T)^k / (k! (2m + 2k + 1)), k=0..12
    MPSGraphTensor *T_sm = [g minimumWithPrimaryTensor:T
                                       secondaryTensor:c_thr
                                                  name:nil];
    MPSGraphTensor *negT_sm = [g negativeWithTensor:T_sm name:nil];
    for (uint32_t m = 0u; m <= mmax; m++) {
        // Compute F_m(T) = sum_{k=0}^{12} (-T)^k / (k! * (2m + 2k + 1))
        double fact[13];
        fact[0] = 1.0;
        for (int k = 1; k <= 12; k++) fact[k] = fact[k - 1] * (double)k;
        MPSGraphTensor *acc =
            [g constantWithScalar:(1.0 / (fact[12] * (double)(2u * m + 25u)))
                         dataType:MPSDataTypeFloat32];
        for (int k = 11; k >= 0; k--) {
            MPSGraphTensor *ck =
                [g constantWithScalar:(1.0 / (fact[k] * (double)(2u * m + 2u * (uint32_t)k + 1u)))
                             dataType:MPSDataTypeFloat32];
            acc = [g additionWithPrimaryTensor:
                         [g multiplicationWithPrimaryTensor:acc
                                            secondaryTensor:negT_sm
                                                       name:nil]
                               secondaryTensor:ck
                                          name:nil];
        }
        F_out[m] = [g selectWithPredicateTensor:is_small
                                     truePredicateTensor:acc
                                    falsePredicateTensor:Fl[m]
                                           name:nil];
    }
    (void)c_two;
    (void)c_one;
}

// 1D axis contraction in MPSGraph for L_ax <= 4 (s/p quartets)
static void cvs_mpsg_axis_contract(MPSGraph *g, uint32_t l_ax, uint32_t rem,
                                   MPSGraphTensor *d_ax,
                                   __strong MPSGraphTensor *W[5],
                                   __strong MPSGraphTensor *in_r[5],
                                   __strong MPSGraphTensor *out_r[5])
{
    const uint32_t mmax = l_ax + rem;
    MPSGraphTensor *prev[5], *cur[5];
    for (uint32_t n = 0u; n <= rem; n++) {
        out_r[n] = [g multiplicationWithPrimaryTensor:W[0]
                                      secondaryTensor:in_r[n]
                                                 name:nil];
    }
    if (l_ax == 0u) return;
    for (uint32_t n = 0u; n <= mmax; n++) prev[n] = in_r[n];
    for (uint32_t n = 0u; n + 1u <= mmax; n++) {
        cur[n] = [g multiplicationWithPrimaryTensor:d_ax
                                    secondaryTensor:in_r[n + 1u]
                                               name:nil];
    }
    for (uint32_t n = 0u; n <= rem; n++) {
        out_r[n] = [g additionWithPrimaryTensor:out_r[n]
                                secondaryTensor:[g multiplicationWithPrimaryTensor:W[1]
                                                                   secondaryTensor:cur[n]
                                                                              name:nil]
                                           name:nil];
    }
    for (uint32_t k = 2u; k <= l_ax; k++) {
        MPSGraphTensor *nxt[5];
        const uint32_t lim = mmax - k;
        MPSGraphTensor *ckm1 = [g constantWithScalar:(double)(k - 1u)
                                            dataType:MPSDataTypeFloat32];
        for (uint32_t n = 0u; n <= lim; n++) {
            nxt[n] = [g additionWithPrimaryTensor:
                            [g multiplicationWithPrimaryTensor:d_ax
                                               secondaryTensor:cur[n + 1u]
                                                          name:nil]
                                  secondaryTensor:
                            [g multiplicationWithPrimaryTensor:ckm1
                                               secondaryTensor:prev[n + 1u]
                                                          name:nil]
                                             name:nil];
        }
        for (uint32_t n = 0u; n <= rem; n++) {
            out_r[n] = [g additionWithPrimaryTensor:out_r[n]
                                    secondaryTensor:[g multiplicationWithPrimaryTensor:W[k]
                                                                       secondaryTensor:nxt[n]
                                                                                  name:nil]
                                               name:nil];
        }
        for (uint32_t n = 0u; n <= lim + 1u; n++) prev[n] = cur[n];
        for (uint32_t n = 0u; n <= lim; n++) cur[n] = nxt[n];
    }
}

// Build MPSGraph for chunked DFT PBE GGA XC (arbitrary N_grid x N_bf, s/p shells)
static int cvs_build_mpsg_dft(chem_vs_state *st)
{
    const uint32_t n = st->mol.basis.n_bf;
    const uint32_t ng = st->dftp.n_grid;
    const uint32_t bc = (ng < CVS_MPSG_DFT_CHUNK) ? ng : CVS_MPSG_DFT_CHUNK;
    st->mpsg_chunk = bc;

    // Pack per-bf descriptor arrays [n, 3] for xyz, alpha[3], coeff[3], dir[3]
    st->mg_sh_xyz = cvs_alloc_shared((size_t)n * 3u * 4u);
    st->mg_sh_a = cvs_alloc_shared((size_t)n * 3u * 4u);
    st->mg_sh_c = cvs_alloc_shared((size_t)n * 3u * 4u);
    st->mg_sh_dir = cvs_alloc_shared((size_t)n * 3u * 4u);
    st->mg_grid_blk = cvs_alloc_shared((size_t)bc * 4u * 4u);
    st->mg_P_buf = cvs_alloc_shared((size_t)n * n * 4u);
    st->mg_vxc_buf = cvs_alloc_shared((size_t)n * n * 4u);
    st->mg_exc_buf = cvs_alloc_shared(64u);
    st->mg_ne_buf = cvs_alloc_shared(64u);
    if (!st->mg_sh_xyz || !st->mg_sh_a || !st->mg_sh_c || !st->mg_sh_dir ||
        !st->mg_grid_blk || !st->mg_P_buf || !st->mg_vxc_buf ||
        !st->mg_exc_buf || !st->mg_ne_buf) {
        return 0;
    }
    float *pxyz = (float *)st->mg_sh_xyz.contents;
    float *pa = (float *)st->mg_sh_a.contents;
    float *pc = (float *)st->mg_sh_c.contents;
    float *pdir = (float *)st->mg_sh_dir.contents;
    for (uint32_t mu = 0u; mu < n; mu++) {
        uint32_t s = st->mol.bf_sh[mu];
        uint32_t c = st->mol.bf_cart[mu];
        uint32_t L = st->mol.smeta[4u * s + 0u];
        uint32_t p0 = st->mol.smeta[4u * s + 1u];
        pxyz[3u * mu + 0u] = st->mol.sgeom[4u * s + 0u];
        pxyz[3u * mu + 1u] = st->mol.sgeom[4u * s + 1u];
        pxyz[3u * mu + 2u] = st->mol.sgeom[4u * s + 2u];
        for (uint32_t k = 0u; k < 3u; k++) {
            pa[3u * mu + k] = st->mol.prims[2u * (p0 + k) + 0u];
            pc[3u * mu + k] = st->mol.prims[2u * (p0 + k) + 1u];
        }
        pdir[3u * mu + 0u] = (float)k_cvs_lx[L][c];
        pdir[3u * mu + 1u] = (float)k_cvs_ly[L][c];
        pdir[3u * mu + 2u] = (float)k_cvs_lz[L][c];
    }
    memcpy(st->mg_P_buf.contents, st->b_dens_in, (size_t)n * n * 4u);

    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *t_grid = [g placeholderWithShape:@[@(bc), @4]
                                            dataType:MPSDataTypeFloat32
                                                name:@"grid"];
    MPSGraphTensor *t_P = [g placeholderWithShape:@[@(n), @(n)]
                                         dataType:MPSDataTypeFloat32
                                             name:@"P"];
    MPSGraphTensor *t_xyz = [g placeholderWithShape:@[@(n), @3]
                                           dataType:MPSDataTypeFloat32
                                               name:@"xyz"];
    MPSGraphTensor *t_a = [g placeholderWithShape:@[@(n), @3]
                                         dataType:MPSDataTypeFloat32
                                             name:@"a"];
    MPSGraphTensor *t_c = [g placeholderWithShape:@[@(n), @3]
                                         dataType:MPSDataTypeFloat32
                                             name:@"c"];
    MPSGraphTensor *t_dir = [g placeholderWithShape:@[@(n), @3]
                                           dataType:MPSDataTypeFloat32
                                               name:@"dir"];

    // Slice grid xyz [bc, 1] and w [bc, 1]
    MPSGraphTensor *gx = [g sliceTensor:t_grid dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *gy = [g sliceTensor:t_grid dimension:1 start:1 length:1 name:nil];
    MPSGraphTensor *gz = [g sliceTensor:t_grid dimension:1 start:2 length:1 name:nil];
    MPSGraphTensor *gw = [g sliceTensor:t_grid dimension:1 start:3 length:1 name:nil];

    // Centers [1, n]
    MPSGraphTensor *sx = [g reshapeTensor:[g sliceTensor:t_xyz dimension:1 start:0 length:1 name:nil]
                                withShape:@[@1, @(n)] name:nil];
    MPSGraphTensor *sy = [g reshapeTensor:[g sliceTensor:t_xyz dimension:1 start:1 length:1 name:nil]
                                withShape:@[@1, @(n)] name:nil];
    MPSGraphTensor *sz = [g reshapeTensor:[g sliceTensor:t_xyz dimension:1 start:2 length:1 name:nil]
                                withShape:@[@1, @(n)] name:nil];

    // dx, dy, dz [bc, n]
    MPSGraphTensor *dx = [g subtractionWithPrimaryTensor:gx secondaryTensor:sx name:nil];
    MPSGraphTensor *dy = [g subtractionWithPrimaryTensor:gy secondaryTensor:sy name:nil];
    MPSGraphTensor *dz = [g subtractionWithPrimaryTensor:gz secondaryTensor:sz name:nil];
    MPSGraphTensor *r2 =
        [g additionWithPrimaryTensor:
               [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dx secondaryTensor:dx name:nil]
                            secondaryTensor:[g multiplicationWithPrimaryTensor:dy secondaryTensor:dy name:nil]
                                       name:nil]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:dz secondaryTensor:dz name:nil]
                                name:nil];

    // Radial sum rad[bc, n] and drad[bc, n] over 3 STO-3G primitives
    MPSGraphTensor *rad = nil, *drad = nil;
    MPSGraphTensor *c_m2 = [g constantWithScalar:-2.0 dataType:MPSDataTypeFloat32];
    for (int k = 0; k < 3; k++) {
        MPSGraphTensor *ak = [g reshapeTensor:[g sliceTensor:t_a dimension:1 start:k length:1 name:nil]
                                    withShape:@[@1, @(n)] name:nil];
        MPSGraphTensor *ck = [g reshapeTensor:[g sliceTensor:t_c dimension:1 start:k length:1 name:nil]
                                    withShape:@[@1, @(n)] name:nil];
        MPSGraphTensor *ek =
            [g multiplicationWithPrimaryTensor:ck
                               secondaryTensor:[g exponentWithTensor:
                                                      [g negativeWithTensor:
                                                             [g multiplicationWithPrimaryTensor:ak
                                                                                secondaryTensor:r2
                                                                                           name:nil]
                                                                       name:nil]
                                                                name:nil]
                                          name:nil];
        MPSGraphTensor *dek =
            [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_m2 secondaryTensor:ak name:nil]
                               secondaryTensor:ek
                                          name:nil];
        rad = (k == 0) ? ek : [g additionWithPrimaryTensor:rad secondaryTensor:ek name:nil];
        drad = (k == 0) ? dek : [g additionWithPrimaryTensor:drad secondaryTensor:dek name:nil];
    }

    // Angular flags lx, ly, lz [1, n] in {0, 1}, is_s = 1 - lx - ly - lz
    MPSGraphTensor *lx = [g reshapeTensor:[g sliceTensor:t_dir dimension:1 start:0 length:1 name:nil]
                                withShape:@[@1, @(n)] name:nil];
    MPSGraphTensor *ly = [g reshapeTensor:[g sliceTensor:t_dir dimension:1 start:1 length:1 name:nil]
                                withShape:@[@1, @(n)] name:nil];
    MPSGraphTensor *lz = [g reshapeTensor:[g sliceTensor:t_dir dimension:1 start:2 length:1 name:nil]
                                withShape:@[@1, @(n)] name:nil];
    MPSGraphTensor *c_one = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *is_s =
        [g subtractionWithPrimaryTensor:c_one
                        secondaryTensor:[g additionWithPrimaryTensor:
                                               [g additionWithPrimaryTensor:lx secondaryTensor:ly name:nil]
                                                     secondaryTensor:lz
                                                                name:nil]
                                   name:nil];
    // poly = is_s + lx*dx + ly*dy + lz*dz
    MPSGraphTensor *poly =
        [g additionWithPrimaryTensor:
               [g additionWithPrimaryTensor:is_s
                            secondaryTensor:[g multiplicationWithPrimaryTensor:lx secondaryTensor:dx name:nil]
                                       name:nil]
                     secondaryTensor:
               [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ly secondaryTensor:dy name:nil]
                            secondaryTensor:[g multiplicationWithPrimaryTensor:lz secondaryTensor:dz name:nil]
                                       name:nil]
                                name:nil];
    MPSGraphTensor *Phi = [g multiplicationWithPrimaryTensor:poly secondaryTensor:rad name:nil];
    MPSGraphTensor *pdrad = [g multiplicationWithPrimaryTensor:poly secondaryTensor:drad name:nil];
    MPSGraphTensor *dPx = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:lx secondaryTensor:rad name:nil]
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:pdrad secondaryTensor:dx name:nil]
                                                  name:nil];
    MPSGraphTensor *dPy = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ly secondaryTensor:rad name:nil]
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:pdrad secondaryTensor:dy name:nil]
                                                  name:nil];
    MPSGraphTensor *dPz = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:lz secondaryTensor:rad name:nil]
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:pdrad secondaryTensor:dz name:nil]
                                                  name:nil];

    // U = Phi * P [bc, n]
    MPSGraphTensor *U = [g matrixMultiplicationWithPrimaryTensor:Phi secondaryTensor:t_P name:nil];
    MPSGraphTensor *rho = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:Phi secondaryTensor:U name:nil]
                                               axes:@[@1] name:nil];
    MPSGraphTensor *c_two = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *grx = [g multiplicationWithPrimaryTensor:c_two
                                             secondaryTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:dPx secondaryTensor:U name:nil]
                                                                                  axes:@[@1] name:nil]
                                                        name:nil];
    MPSGraphTensor *gry = [g multiplicationWithPrimaryTensor:c_two
                                             secondaryTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:dPy secondaryTensor:U name:nil]
                                                                                  axes:@[@1] name:nil]
                                                        name:nil];
    MPSGraphTensor *grz = [g multiplicationWithPrimaryTensor:c_two
                                             secondaryTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:dPz secondaryTensor:U name:nil]
                                                                                  axes:@[@1] name:nil]
                                                        name:nil];
    MPSGraphTensor *gam =
        [g additionWithPrimaryTensor:
               [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:grx secondaryTensor:grx name:nil]
                            secondaryTensor:[g multiplicationWithPrimaryTensor:gry secondaryTensor:gry name:nil]
                                       name:nil]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:grz secondaryTensor:grz name:nil]
                                name:nil];

    // Safe rho mask (rho > rho_tol and gw > 0)
    MPSGraphTensor *c_rtol = [g constantWithScalar:(double)st->dftp.rho_tol dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_zero = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *mask_b = [g greaterThanWithPrimaryTensor:rho secondaryTensor:c_rtol name:nil];
    MPSGraphTensor *rsafe = [g maximumWithPrimaryTensor:rho secondaryTensor:c_rtol name:nil];

    // Slater + VWN5 + PBE GGA in MPSGraph
    MPSGraphTensor *c_third = [g constantWithScalar:(1.0 / 3.0) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *r13 = [g powerWithPrimaryTensor:rsafe secondaryTensor:c_third name:nil];
    MPSGraphTensor *c_cx = [g constantWithScalar:-0.7385587663820224 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ex_lda = [g multiplicationWithPrimaryTensor:c_cx secondaryTensor:r13 name:nil];
    MPSGraphTensor *vx_lda = [g multiplicationWithPrimaryTensor:[g constantWithScalar:(4.0 / 3.0) dataType:MPSDataTypeFloat32]
                                                secondaryTensor:ex_lda name:nil];
    // PW92 LDA correlation in MPSGraph (exact PBE 1996)
    MPSGraphTensor *rs_fac = [g constantWithScalar:pow(3.0 / (4.0 * CVS_PI), 1.0 / 3.0) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *rs_t = [g divisionWithPrimaryTensor:rs_fac secondaryTensor:r13 name:nil];
    MPSGraphTensor *sqrs = [g squareRootWithTensor:rs_t name:nil];
    MPSGraphTensor *rs2 = [g multiplicationWithPrimaryTensor:rs_t secondaryTensor:rs_t name:nil];
    MPSGraphTensor *rs32 = [g multiplicationWithPrimaryTensor:rs_t secondaryTensor:sqrs name:nil];
    MPSGraphTensor *c_m2Ac = [g constantWithScalar:(-2.0 * 0.0310907) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_2Ac = [g constantWithScalar:(2.0 * 0.0310907) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_Ac = [g constantWithScalar:0.0310907 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_a1 = [g constantWithScalar:0.21370 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *Q0 = [g multiplicationWithPrimaryTensor:c_m2Ac
                                            secondaryTensor:[g additionWithPrimaryTensor:c_one
                                                                         secondaryTensor:[g multiplicationWithPrimaryTensor:c_a1 secondaryTensor:rs_t name:nil]
                                                                                    name:nil]
                                                       name:nil];
    MPSGraphTensor *Q1 =
        [g multiplicationWithPrimaryTensor:c_2Ac
                           secondaryTensor:
             [g additionWithPrimaryTensor:
                  [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:7.5957 dataType:MPSDataTypeFloat32] secondaryTensor:sqrs name:nil]
                               secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:3.5876 dataType:MPSDataTypeFloat32] secondaryTensor:rs_t name:nil]
                                          name:nil]
                             secondaryTensor:
                  [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:1.6382 dataType:MPSDataTypeFloat32] secondaryTensor:rs32 name:nil]
                               secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.49294 dataType:MPSDataTypeFloat32] secondaryTensor:rs2 name:nil]
                                          name:nil]
                                        name:nil]
                                      name:nil];
    MPSGraphTensor *dQ1 =
        [g multiplicationWithPrimaryTensor:c_Ac
                           secondaryTensor:
             [g additionWithPrimaryTensor:
                  [g additionWithPrimaryTensor:[g divisionWithPrimaryTensor:[g constantWithScalar:7.5957 dataType:MPSDataTypeFloat32] secondaryTensor:sqrs name:nil]
                               secondaryTensor:[g constantWithScalar:(2.0 * 3.5876) dataType:MPSDataTypeFloat32]
                                          name:nil]
                             secondaryTensor:
                  [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:(3.0 * 1.6382) dataType:MPSDataTypeFloat32] secondaryTensor:sqrs name:nil]
                               secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:(4.0 * 0.49294) dataType:MPSDataTypeFloat32] secondaryTensor:rs_t name:nil]
                                          name:nil]
                                        name:nil]
                                      name:nil];
    MPSGraphTensor *lp = [g logarithmWithTensor:[g additionWithPrimaryTensor:c_one
                                                             secondaryTensor:[g reciprocalWithTensor:Q1 name:nil]
                                                                        name:nil]
                                           name:nil];
    MPSGraphTensor *ec_lda = [g multiplicationWithPrimaryTensor:Q0 secondaryTensor:lp name:nil];
    MPSGraphTensor *dec_drs =
        [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:(-2.0 * 0.0310907 * 0.21370) dataType:MPSDataTypeFloat32]
                                                         secondaryTensor:lp name:nil]
                        secondaryTensor:[g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:Q0 secondaryTensor:dQ1 name:nil]
                                                     secondaryTensor:[g multiplicationWithPrimaryTensor:Q1
                                                                                        secondaryTensor:[g additionWithPrimaryTensor:Q1 secondaryTensor:c_one name:nil]
                                                                                                   name:nil]
                                                                name:nil]
                                   name:nil];
    MPSGraphTensor *vc_lda =
        [g subtractionWithPrimaryTensor:ec_lda
                        secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:rs_t secondaryTensor:c_third name:nil]
                                                           secondaryTensor:dec_drs name:nil]
                                   name:nil];

    // PBE exchange
    MPSGraphTensor *kf = [g multiplicationWithPrimaryTensor:[g constantWithScalar:pow(3.0 * CVS_PI * CVS_PI, 1.0 / 3.0) dataType:MPSDataTypeFloat32]
                                            secondaryTensor:r13 name:nil];
    MPSGraphTensor *den_s = [g multiplicationWithPrimaryTensor:c_two
                                               secondaryTensor:[g multiplicationWithPrimaryTensor:kf secondaryTensor:rsafe name:nil]
                                                          name:nil];
    MPSGraphTensor *den_s2 = [g multiplicationWithPrimaryTensor:den_s secondaryTensor:den_s name:nil];
    MPSGraphTensor *s2 = [g divisionWithPrimaryTensor:gam secondaryTensor:den_s2 name:nil];
    MPSGraphTensor *c_kap = [g constantWithScalar:0.804 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_mu = [g constantWithScalar:0.2195149727645171 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *uk = [g additionWithPrimaryTensor:c_one
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:(0.2195149727645171 / 0.804) dataType:MPSDataTypeFloat32]
                                                                         secondaryTensor:s2 name:nil]
                                                 name:nil];
    MPSGraphTensor *Fx = [g subtractionWithPrimaryTensor:[g constantWithScalar:1.804 dataType:MPSDataTypeFloat32]
                                         secondaryTensor:[g divisionWithPrimaryTensor:c_kap secondaryTensor:uk name:nil]
                                                    name:nil];
    MPSGraphTensor *dFx = [g divisionWithPrimaryTensor:c_mu
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:uk secondaryTensor:uk name:nil]
                                                  name:nil];
    MPSGraphTensor *ex_pbe = [g multiplicationWithPrimaryTensor:ex_lda secondaryTensor:Fx name:nil];
    MPSGraphTensor *vx_r = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:vx_lda secondaryTensor:Fx name:nil]
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:(8.0 / 3.0) dataType:MPSDataTypeFloat32]
                                                                              secondaryTensor:[g multiplicationWithPrimaryTensor:ex_lda
                                                                                                                 secondaryTensor:[g multiplicationWithPrimaryTensor:dFx secondaryTensor:s2 name:nil]
                                                                                                                            name:nil]
                                                                                         name:nil]
                                                      name:nil];
    MPSGraphTensor *vx_g = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:rsafe
                                                                           secondaryTensor:[g multiplicationWithPrimaryTensor:ex_lda secondaryTensor:dFx name:nil]
                                                                                      name:nil]
                                        secondaryTensor:den_s2 name:nil];

    // PBE correlation
    MPSGraphTensor *ks = [g squareRootWithTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:(4.0 / CVS_PI) dataType:MPSDataTypeFloat32]
                                                                    secondaryTensor:kf name:nil]
                                            name:nil];
    MPSGraphTensor *den_t = [g multiplicationWithPrimaryTensor:c_two
                                               secondaryTensor:[g multiplicationWithPrimaryTensor:ks secondaryTensor:rsafe name:nil]
                                                          name:nil];
    MPSGraphTensor *den_t2 = [g multiplicationWithPrimaryTensor:den_t secondaryTensor:den_t name:nil];
    MPSGraphTensor *t2p = [g divisionWithPrimaryTensor:gam secondaryTensor:den_t2 name:nil];
    const double bg = 0.06672455060314922 / 0.031090690869654895;
    MPSGraphTensor *c_gamp = [g constantWithScalar:0.031090690869654895 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_bg = [g constantWithScalar:bg dataType:MPSDataTypeFloat32];
    MPSGraphTensor *u_ec = [g divisionWithPrimaryTensor:[g negativeWithTensor:ec_lda name:nil]
                                        secondaryTensor:c_gamp name:nil];
    MPSGraphTensor *u_cl = [g clampWithTensor:u_ec
                               minValueTensor:[g constantWithScalar:1.0e-7 dataType:MPSDataTypeFloat32]
                               maxValueTensor:[g constantWithScalar:35.0 dataType:MPSDataTypeFloat32]
                                         name:nil];
    MPSGraphTensor *expu = [g exponentWithTensor:u_cl name:nil];
    MPSGraphTensor *em1 = [g subtractionWithPrimaryTensor:expu secondaryTensor:c_one name:nil];
    MPSGraphTensor *Ap = [g divisionWithPrimaryTensor:c_bg secondaryTensor:em1 name:nil];
    MPSGraphTensor *At2 = [g multiplicationWithPrimaryTensor:Ap secondaryTensor:t2p name:nil];
    MPSGraphTensor *num_h = [g additionWithPrimaryTensor:c_one secondaryTensor:At2 name:nil];
    MPSGraphTensor *den_h = [g additionWithPrimaryTensor:num_h
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:At2 secondaryTensor:At2 name:nil]
                                                    name:nil];
    MPSGraphTensor *nd = [g divisionWithPrimaryTensor:num_h secondaryTensor:den_h name:nil];
    MPSGraphTensor *arg_h = [g additionWithPrimaryTensor:c_one
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:c_bg
                                                                            secondaryTensor:[g multiplicationWithPrimaryTensor:t2p secondaryTensor:nd name:nil]
                                                                                       name:nil]
                                                    name:nil];
    MPSGraphTensor *H_val = [g multiplicationWithPrimaryTensor:c_gamp
                                               secondaryTensor:[g logarithmWithTensor:arg_h name:nil]
                                                          name:nil];
    MPSGraphTensor *d_nd =
        [g divisionWithPrimaryTensor:[g negativeWithTensor:[g multiplicationWithPrimaryTensor:At2
                                                                              secondaryTensor:[g additionWithPrimaryTensor:c_two secondaryTensor:At2 name:nil]
                                                                                         name:nil]
                                                      name:nil]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:den_h secondaryTensor:den_h name:nil]
                                name:nil];
    MPSGraphTensor *darg_dt2 =
        [g multiplicationWithPrimaryTensor:c_bg
                           secondaryTensor:[g additionWithPrimaryTensor:nd
                                                        secondaryTensor:[g multiplicationWithPrimaryTensor:At2 secondaryTensor:d_nd name:nil]
                                                                   name:nil]
                                      name:nil];
    MPSGraphTensor *darg_dA =
        [g multiplicationWithPrimaryTensor:c_bg
                           secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t2p secondaryTensor:t2p name:nil]
                                                              secondaryTensor:d_nd name:nil]
                                      name:nil];
    MPSGraphTensor *dA_dec =
        [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:Ap secondaryTensor:expu name:nil]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:c_gamp secondaryTensor:em1 name:nil]
                                name:nil];
    MPSGraphTensor *dH_dt2 = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_gamp secondaryTensor:darg_dt2 name:nil]
                                          secondaryTensor:arg_h name:nil];
    MPSGraphTensor *dH_dec = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_gamp
                                                                             secondaryTensor:[g multiplicationWithPrimaryTensor:darg_dA secondaryTensor:dA_dec name:nil]
                                                                                        name:nil]
                                          secondaryTensor:arg_h name:nil];
    MPSGraphTensor *dec_dr = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:vc_lda secondaryTensor:ec_lda name:nil]
                                          secondaryTensor:rsafe name:nil];
    MPSGraphTensor *dt2_dr = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:(-7.0 / 3.0) dataType:MPSDataTypeFloat32]
                                                                             secondaryTensor:t2p name:nil]
                                          secondaryTensor:rsafe name:nil];
    MPSGraphTensor *vc_r =
        [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:vc_lda secondaryTensor:H_val name:nil]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:rsafe
                                                        secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dH_dec secondaryTensor:dec_dr name:nil]
                                                                                     secondaryTensor:[g multiplicationWithPrimaryTensor:dH_dt2 secondaryTensor:dt2_dr name:nil]
                                                                                                name:nil]
                                                                   name:nil]
                                name:nil];
    MPSGraphTensor *vc_g = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:rsafe secondaryTensor:dH_dt2 name:nil]
                                        secondaryTensor:den_t2 name:nil];

    MPSGraphTensor *exc_pt = [g additionWithPrimaryTensor:ex_pbe
                                          secondaryTensor:[g additionWithPrimaryTensor:ec_lda secondaryTensor:H_val name:nil]
                                                     name:nil];
    MPSGraphTensor *vr = [g additionWithPrimaryTensor:vx_r secondaryTensor:vc_r name:nil];
    MPSGraphTensor *vg = [g additionWithPrimaryTensor:vx_g secondaryTensor:vc_g name:nil];

    // Mask out rho <= rho_tol
    MPSGraphTensor *w_eff = [g selectWithPredicateTensor:mask_b truePredicateTensor:gw falsePredicateTensor:c_zero name:nil];
    MPSGraphTensor *cr = [g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5 dataType:MPSDataTypeFloat32]
                                            secondaryTensor:[g multiplicationWithPrimaryTensor:w_eff secondaryTensor:vr name:nil]
                                                       name:nil];
    MPSGraphTensor *w2vg = [g multiplicationWithPrimaryTensor:c_two
                                              secondaryTensor:[g multiplicationWithPrimaryTensor:w_eff secondaryTensor:vg name:nil]
                                                         name:nil];
    MPSGraphTensor *W_mat =
        [g additionWithPrimaryTensor:
               [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cr secondaryTensor:Phi name:nil]
                            secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:w2vg secondaryTensor:grx name:nil]
                                                               secondaryTensor:dPx name:nil]
                                       name:nil]
                     secondaryTensor:
               [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:w2vg secondaryTensor:gry name:nil]
                                                               secondaryTensor:dPy name:nil]
                            secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:w2vg secondaryTensor:grz name:nil]
                                                               secondaryTensor:dPz name:nil]
                                       name:nil]
                                name:nil];

    MPSGraphTensor *Wt = [g transposeTensor:W_mat dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *M_mat = [g matrixMultiplicationWithPrimaryTensor:Wt secondaryTensor:Phi name:nil];
    MPSGraphTensor *Mt = [g transposeTensor:M_mat dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *Vxc = [g additionWithPrimaryTensor:M_mat secondaryTensor:Mt name:nil];
    MPSGraphTensor *wr = [g multiplicationWithPrimaryTensor:w_eff secondaryTensor:rho name:nil];
    MPSGraphTensor *exc_sum = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:wr secondaryTensor:exc_pt name:nil]
                                                   axes:@[@0, @1] name:nil];
    MPSGraphTensor *ne_sum = [g reductionSumWithTensor:wr axes:@[@0, @1] name:nil];

    MPSGraphCompilationDescriptor *cd1 = [[MPSGraphCompilationDescriptor alloc] init];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphCompilationDescriptor *cd0 = [[MPSGraphCompilationDescriptor alloc] init];
    cd0.optimizationLevel = MPSGraphOptimizationLevel0;
    MPSGraphExecutionDescriptor *ed1 = [[MPSGraphExecutionDescriptor alloc] init];
    ed1.compilationDescriptor = cd1;
    MPSGraphExecutionDescriptor *ed0 = [[MPSGraphExecutionDescriptor alloc] init];
    ed0.compilationDescriptor = cd0;

    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_cvs_dev];
    NSDictionary *tfeeds = @{
        t_grid : [[MPSGraphShapedType alloc] initWithShape:@[@(bc), @4] dataType:MPSDataTypeFloat32],
        t_P : [[MPSGraphShapedType alloc] initWithShape:@[@(n), @(n)] dataType:MPSDataTypeFloat32],
        t_xyz : [[MPSGraphShapedType alloc] initWithShape:@[@(n), @3] dataType:MPSDataTypeFloat32],
        t_a : [[MPSGraphShapedType alloc] initWithShape:@[@(n), @3] dataType:MPSDataTypeFloat32],
        t_c : [[MPSGraphShapedType alloc] initWithShape:@[@(n), @3] dataType:MPSDataTypeFloat32],
        t_dir : [[MPSGraphShapedType alloc] initWithShape:@[@(n), @3] dataType:MPSDataTypeFloat32],
    };
    NSArray<MPSGraphTensor *> *outs = @[ Vxc, exc_sum, ne_sum ];
    MPSGraphExecutable *ex1 = [g compileWithDevice:mdev feeds:tfeeds targetTensors:outs targetOperations:nil compilationDescriptor:cd1];
    MPSGraphExecutable *ex0 = [g compileWithDevice:mdev feeds:tfeeds targetTensors:outs targetOperations:nil compilationDescriptor:cd0];
    if (!ex1 || !ex0) return 0;

    st->mg_graph = g;
    st->mg_in0 = t_grid; st->mg_in1 = t_P; st->mg_in2 = t_xyz;
    st->mg_in3 = t_a; st->mg_in4 = t_c; st->mg_in5 = t_dir;
    st->mg_out0 = Vxc; st->mg_out1 = exc_sum; st->mg_out2 = ne_sum;
    st->mg_ed_l1 = ed1; st->mg_ed_l0 = ed0;
    st->mg_ex_l1 = ex1; st->mg_ex_l0 = ex0;
    return 1;
}

static bm_status run_mpsg_dft(chem_vs_state *st, cvs_cand c)
{
    const uint32_t n = st->mol.basis.n_bf;
    const uint32_t ng = st->dftp.n_grid;
    const uint32_t bc = st->mpsg_chunk;
    const size_t nn = (size_t)n * n;
    memset(st->b_vxc_out, 0, nn * sizeof(float));
    double tot_exc = 0.0, tot_ne = 0.0;

    MPSGraphTensorData *td_P = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_P_buf shape:@[@(n), @(n)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_xyz = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_sh_xyz shape:@[@(n), @3] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_a = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_sh_a shape:@[@(n), @3] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_c = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_sh_c shape:@[@(n), @3] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_dir = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_sh_dir shape:@[@(n), @3] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_vxc = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_vxc_buf shape:@[@(n), @(n)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_exc = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_exc_buf shape:@[@1, @1] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ne = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_ne_buf shape:@[@1, @1] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_g = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_grid_blk shape:@[@(bc), @4] dataType:MPSDataTypeFloat32];

    for (uint32_t g0 = 0u; g0 < ng; g0 += bc) {
        uint32_t cur = (ng - g0 > bc) ? bc : (ng - g0);
        memcpy(st->mg_grid_blk.contents, st->b_grid + (size_t)g0 * 4u, (size_t)cur * 16u);
        if (cur < bc) {
            memset((float *)st->mg_grid_blk.contents + (size_t)cur * 4u, 0,
                   (size_t)(bc - cur) * 16u);
        }
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_cvs_q];
        if (!mcb) return BM_ERR_METAL;
        if (c == CC_MPSG_EX_L1 || c == CC_MPSG_EX_L0) {
            MPSGraphExecutable *ex = (c == CC_MPSG_EX_L1) ? st->mg_ex_l1 : st->mg_ex_l0;
            // Executable input order matches feedTensors order
            NSMutableArray<MPSGraphTensorData *> *inArr = [NSMutableArray arrayWithCapacity:6];
            for (MPSGraphTensor *ft in ex.feedTensors) {
                if (ft == st->mg_in0) [inArr addObject:td_g];
                else if (ft == st->mg_in1) [inArr addObject:td_P];
                else if (ft == st->mg_in2) [inArr addObject:td_xyz];
                else if (ft == st->mg_in3) [inArr addObject:td_a];
                else if (ft == st->mg_in4) [inArr addObject:td_c];
                else [inArr addObject:td_dir];
            }
            [ex encodeToCommandBuffer:mcb
                          inputsArray:inArr
                         resultsArray:@[ td_vxc, td_exc, td_ne ]
                  executionDescriptor:nil];
        } else {
            NSDictionary *feeds = @{
                st->mg_in0 : td_g, st->mg_in1 : td_P, st->mg_in2 : td_xyz,
                st->mg_in3 : td_a, st->mg_in4 : td_c, st->mg_in5 : td_dir,
            };
            NSDictionary *res = @{
                st->mg_out0 : td_vxc, st->mg_out1 : td_exc, st->mg_out2 : td_ne,
            };
            [st->mg_graph encodeToCommandBuffer:mcb
                                          feeds:feeds
                               targetOperations:nil
                              resultsDictionary:res
                            executionDescriptor:(c == CC_MPSG_L1 ? st->mg_ed_l1 : st->mg_ed_l0)];
        }
        bm_status ws = cvs_wait_mps_cb(mcb);
        if (ws != BM_OK) return ws;
        vDSP_vadd(st->b_vxc_out, 1, (const float *)st->mg_vxc_buf.contents, 1,
                  st->b_vxc_out, 1, (vDSP_Length)nn);
        tot_exc += (double)((const float *)st->mg_exc_buf.contents)[0];
        tot_ne += (double)((const float *)st->mg_ne_buf.contents)[0];
    }
    st->b_exc_out[0] = (float)tot_exc;
    st->b_exc_out[1] = (float)tot_ne;
    return BM_OK;
}

// Build MPSGraph for chunked 4-center s/p ERI quartets
static int cvs_build_mpsg_eri(chem_vs_state *st)
{
    const uint32_t n = st->mol.basis.n_bf;
    const uint32_t nq = st->erip.n_quartets;
    const uint32_t bc = (nq < CVS_MPSG_ERI_CHUNK) ? nq : CVS_MPSG_ERI_CHUNK;
    st->mpsg_chunk = bc;

    st->mg_bf_xyz = cvs_alloc_shared((size_t)n * 3u * 4u);
    st->mg_bf_a = cvs_alloc_shared((size_t)n * 3u * 4u);
    st->mg_bf_c = cvs_alloc_shared((size_t)n * 3u * 4u);
    st->mg_bf_dir = cvs_alloc_shared((size_t)n * 3u * 4u);
    st->mg_q_blk = cvs_alloc_shared((size_t)bc * 4u * 4u);
    st->mg_eri_blk = cvs_alloc_shared((size_t)bc * 4u);
    if (!st->mg_bf_xyz || !st->mg_bf_a || !st->mg_bf_c || !st->mg_bf_dir ||
        !st->mg_q_blk || !st->mg_eri_blk) {
        return 0;
    }
    float *pxyz = (float *)st->mg_bf_xyz.contents;
    float *pa = (float *)st->mg_bf_a.contents;
    float *pc = (float *)st->mg_bf_c.contents;
    float *pdir = (float *)st->mg_bf_dir.contents;
    for (uint32_t mu = 0u; mu < n; mu++) {
        uint32_t s = st->mol.bf_sh[mu];
        uint32_t c = st->mol.bf_cart[mu];
        uint32_t L = st->mol.smeta[4u * s + 0u];
        uint32_t p0 = st->mol.smeta[4u * s + 1u];
        pxyz[3u * mu + 0u] = st->mol.sgeom[4u * s + 0u];
        pxyz[3u * mu + 1u] = st->mol.sgeom[4u * s + 1u];
        pxyz[3u * mu + 2u] = st->mol.sgeom[4u * s + 2u];
        for (uint32_t k = 0u; k < 3u; k++) {
            pa[3u * mu + k] = st->mol.prims[2u * (p0 + k) + 0u];
            pc[3u * mu + k] = st->mol.prims[2u * (p0 + k) + 1u];
        }
        pdir[3u * mu + 0u] = (float)k_cvs_lx[L][c];
        pdir[3u * mu + 1u] = (float)k_cvs_ly[L][c];
        pdir[3u * mu + 2u] = (float)k_cvs_lz[L][c];
    }

    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *t_q = [g placeholderWithShape:@[@(bc), @4]
                                         dataType:MPSDataTypeInt32
                                             name:@"q"];
    MPSGraphTensor *t_xyz = [g placeholderWithShape:@[@(n), @3]
                                           dataType:MPSDataTypeFloat32
                                               name:@"xyz"];
    MPSGraphTensor *t_a = [g placeholderWithShape:@[@(n), @3]
                                         dataType:MPSDataTypeFloat32
                                             name:@"a"];
    MPSGraphTensor *t_c = [g placeholderWithShape:@[@(n), @3]
                                         dataType:MPSDataTypeFloat32
                                             name:@"c"];
    MPSGraphTensor *t_dir = [g placeholderWithShape:@[@(n), @3]
                                           dataType:MPSDataTypeFloat32
                                               name:@"dir"];

    MPSGraphTensor *ia = [g reshapeTensor:[g sliceTensor:t_q dimension:1 start:0 length:1 name:nil] withShape:@[@(bc)] name:nil];
    MPSGraphTensor *ib = [g reshapeTensor:[g sliceTensor:t_q dimension:1 start:1 length:1 name:nil] withShape:@[@(bc)] name:nil];
    MPSGraphTensor *ic = [g reshapeTensor:[g sliceTensor:t_q dimension:1 start:2 length:1 name:nil] withShape:@[@(bc)] name:nil];
    MPSGraphTensor *id_ = [g reshapeTensor:[g sliceTensor:t_q dimension:1 start:3 length:1 name:nil] withShape:@[@(bc)] name:nil];

    // Gather centers [bc, 3], exponents [bc, 3], coeffs [bc, 3], dir [bc, 3]
    MPSGraphTensor *Axyz = [g gatherWithUpdatesTensor:t_xyz indicesTensor:ia axis:0 batchDimensions:0 name:nil];
    MPSGraphTensor *Bxyz = [g gatherWithUpdatesTensor:t_xyz indicesTensor:ib axis:0 batchDimensions:0 name:nil];
    MPSGraphTensor *Cxyz = [g gatherWithUpdatesTensor:t_xyz indicesTensor:ic axis:0 batchDimensions:0 name:nil];
    MPSGraphTensor *Dxyz = [g gatherWithUpdatesTensor:t_xyz indicesTensor:id_ axis:0 batchDimensions:0 name:nil];

    MPSGraphTensor *Aa = [g gatherWithUpdatesTensor:t_a indicesTensor:ia axis:0 batchDimensions:0 name:nil];
    MPSGraphTensor *Ba = [g gatherWithUpdatesTensor:t_a indicesTensor:ib axis:0 batchDimensions:0 name:nil];
    MPSGraphTensor *Ca = [g gatherWithUpdatesTensor:t_a indicesTensor:ic axis:0 batchDimensions:0 name:nil];
    MPSGraphTensor *Da = [g gatherWithUpdatesTensor:t_a indicesTensor:id_ axis:0 batchDimensions:0 name:nil];

    MPSGraphTensor *Ac = [g gatherWithUpdatesTensor:t_c indicesTensor:ia axis:0 batchDimensions:0 name:nil];
    MPSGraphTensor *Bc = [g gatherWithUpdatesTensor:t_c indicesTensor:ib axis:0 batchDimensions:0 name:nil];
    MPSGraphTensor *Cc = [g gatherWithUpdatesTensor:t_c indicesTensor:ic axis:0 batchDimensions:0 name:nil];
    MPSGraphTensor *Dc = [g gatherWithUpdatesTensor:t_c indicesTensor:id_ axis:0 batchDimensions:0 name:nil];

    MPSGraphTensor *Ad = [g gatherWithUpdatesTensor:t_dir indicesTensor:ia axis:0 batchDimensions:0 name:nil];
    MPSGraphTensor *Bd = [g gatherWithUpdatesTensor:t_dir indicesTensor:ib axis:0 batchDimensions:0 name:nil];
    MPSGraphTensor *Cd = [g gatherWithUpdatesTensor:t_dir indicesTensor:ic axis:0 batchDimensions:0 name:nil];
    MPSGraphTensor *Dd = [g gatherWithUpdatesTensor:t_dir indicesTensor:id_ axis:0 batchDimensions:0 name:nil];

    // Reshape primitive pairs to [bc, 9] (bra) and [bc, 9] (ket) -> broadcast [bc, 9, 9]
    MPSGraphTensor *Aa9 = [g reshapeTensor:Aa withShape:@[@(bc), @3, @1] name:nil];
    MPSGraphTensor *Ba9 = [g reshapeTensor:Ba withShape:@[@(bc), @1, @3] name:nil];
    MPSGraphTensor *Ac9 = [g reshapeTensor:Ac withShape:@[@(bc), @3, @1] name:nil];
    MPSGraphTensor *Bc9 = [g reshapeTensor:Bc withShape:@[@(bc), @1, @3] name:nil];
    MPSGraphTensor *gab = [g reshapeTensor:[g additionWithPrimaryTensor:Aa9 secondaryTensor:Ba9 name:nil]
                                 withShape:@[@(bc), @9, @1] name:nil];
    MPSGraphTensor *inv_gab = [g reciprocalWithTensor:gab name:nil];
    MPSGraphTensor *inv_2gab = [g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5 dataType:MPSDataTypeFloat32]
                                                  secondaryTensor:inv_gab name:nil];
    MPSGraphTensor *ab_diff = [g subtractionWithPrimaryTensor:Axyz secondaryTensor:Bxyz name:nil];
    MPSGraphTensor *ab2 = [g reshapeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:ab_diff secondaryTensor:ab_diff name:nil]
                                                                axes:@[@1] name:nil]
                                 withShape:@[@(bc), @1, @1] name:nil];
    MPSGraphTensor *ab_prod = [g reshapeTensor:[g multiplicationWithPrimaryTensor:Aa9 secondaryTensor:Ba9 name:nil]
                                     withShape:@[@(bc), @9, @1] name:nil];
    MPSGraphTensor *kab = [g exponentWithTensor:[g negativeWithTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ab_prod secondaryTensor:inv_gab name:nil]
                                                                                         secondaryTensor:ab2 name:nil]
                                                                 name:nil]
                                           name:nil];
    MPSGraphTensor *cc_ab = [g multiplicationWithPrimaryTensor:[g reshapeTensor:[g multiplicationWithPrimaryTensor:Ac9 secondaryTensor:Bc9 name:nil]
                                                                      withShape:@[@(bc), @9, @1] name:nil]
                                               secondaryTensor:kab name:nil];

    // Ket [bc, 1, 9]
    MPSGraphTensor *Ca9 = [g reshapeTensor:Ca withShape:@[@(bc), @3, @1] name:nil];
    MPSGraphTensor *Da9 = [g reshapeTensor:Da withShape:@[@(bc), @1, @3] name:nil];
    MPSGraphTensor *Cc9 = [g reshapeTensor:Cc withShape:@[@(bc), @3, @1] name:nil];
    MPSGraphTensor *Dc9 = [g reshapeTensor:Dc withShape:@[@(bc), @1, @3] name:nil];
    MPSGraphTensor *gcd = [g reshapeTensor:[g additionWithPrimaryTensor:Ca9 secondaryTensor:Da9 name:nil]
                                 withShape:@[@(bc), @1, @9] name:nil];
    MPSGraphTensor *inv_gcd = [g reciprocalWithTensor:gcd name:nil];
    MPSGraphTensor *inv_2gcd = [g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5 dataType:MPSDataTypeFloat32]
                                                  secondaryTensor:inv_gcd name:nil];
    MPSGraphTensor *cd_diff = [g subtractionWithPrimaryTensor:Cxyz secondaryTensor:Dxyz name:nil];
    MPSGraphTensor *cd2 = [g reshapeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:cd_diff secondaryTensor:cd_diff name:nil]
                                                                axes:@[@1] name:nil]
                                 withShape:@[@(bc), @1, @1] name:nil];
    MPSGraphTensor *cd_prod = [g reshapeTensor:[g multiplicationWithPrimaryTensor:Ca9 secondaryTensor:Da9 name:nil]
                                     withShape:@[@(bc), @1, @9] name:nil];
    MPSGraphTensor *kcd = [g exponentWithTensor:[g negativeWithTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cd_prod secondaryTensor:inv_gcd name:nil]
                                                                                         secondaryTensor:cd2 name:nil]
                                                                 name:nil]
                                           name:nil];
    MPSGraphTensor *cc_cd = [g multiplicationWithPrimaryTensor:[g reshapeTensor:[g multiplicationWithPrimaryTensor:Cc9 secondaryTensor:Dc9 name:nil]
                                                                      withShape:@[@(bc), @1, @9] name:nil]
                                               secondaryTensor:kcd name:nil];

    // Weight fractions wa = alpha/gab, wb = beta/gab [bc, 9, 1]; wc, wd [bc, 1, 9]
    MPSGraphTensor *wa = [g multiplicationWithPrimaryTensor:[g reshapeTensor:[g additionWithPrimaryTensor:Aa9 secondaryTensor:[g constantWithScalar:0.0 shape:@[@1, @1, @3] dataType:MPSDataTypeFloat32] name:nil]
                                                                   withShape:@[@(bc), @9, @1] name:nil]
                                            secondaryTensor:inv_gab name:nil];
    MPSGraphTensor *wb = [g subtractionWithPrimaryTensor:[g constantWithScalar:1.0 dataType:MPSDataTypeFloat32] secondaryTensor:wa name:nil];
    MPSGraphTensor *wc = [g multiplicationWithPrimaryTensor:[g reshapeTensor:[g additionWithPrimaryTensor:Ca9 secondaryTensor:[g constantWithScalar:0.0 shape:@[@1, @1, @3] dataType:MPSDataTypeFloat32] name:nil]
                                                                   withShape:@[@(bc), @1, @9] name:nil]
                                            secondaryTensor:inv_gcd name:nil];
    MPSGraphTensor *wd = [g subtractionWithPrimaryTensor:[g constantWithScalar:1.0 dataType:MPSDataTypeFloat32] secondaryTensor:wc name:nil];

    MPSGraphTensor *c_one = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *W_ax[3][5];
    MPSGraphTensor *pq_ax[3];
    for (int ax = 0; ax < 3; ax++) {
        MPSGraphTensor *ax_a = [g reshapeTensor:[g sliceTensor:Axyz dimension:1 start:ax length:1 name:nil] withShape:@[@(bc), @1, @1] name:nil];
        MPSGraphTensor *ax_b = [g reshapeTensor:[g sliceTensor:Bxyz dimension:1 start:ax length:1 name:nil] withShape:@[@(bc), @1, @1] name:nil];
        MPSGraphTensor *ax_c = [g reshapeTensor:[g sliceTensor:Cxyz dimension:1 start:ax length:1 name:nil] withShape:@[@(bc), @1, @1] name:nil];
        MPSGraphTensor *ax_d = [g reshapeTensor:[g sliceTensor:Dxyz dimension:1 start:ax length:1 name:nil] withShape:@[@(bc), @1, @1] name:nil];
        MPSGraphTensor *p_ax = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:wa secondaryTensor:ax_a name:nil]
                                            secondaryTensor:[g multiplicationWithPrimaryTensor:wb secondaryTensor:ax_b name:nil]
                                                       name:nil];
        MPSGraphTensor *q_ax = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:wc secondaryTensor:ax_c name:nil]
                                            secondaryTensor:[g multiplicationWithPrimaryTensor:wd secondaryTensor:ax_d name:nil]
                                                       name:nil];
        pq_ax[ax] = [g subtractionWithPrimaryTensor:p_ax secondaryTensor:q_ax name:nil];
        MPSGraphTensor *pa_ax = [g subtractionWithPrimaryTensor:p_ax secondaryTensor:ax_a name:nil];
        MPSGraphTensor *pb_ax = [g subtractionWithPrimaryTensor:p_ax secondaryTensor:ax_b name:nil];
        MPSGraphTensor *qc_ax = [g subtractionWithPrimaryTensor:q_ax secondaryTensor:ax_c name:nil];
        MPSGraphTensor *qd_ax = [g subtractionWithPrimaryTensor:q_ax secondaryTensor:ax_d name:nil];

        MPSGraphTensor *la = [g reshapeTensor:[g sliceTensor:Ad dimension:1 start:ax length:1 name:nil] withShape:@[@(bc), @1, @1] name:nil];
        MPSGraphTensor *lb = [g reshapeTensor:[g sliceTensor:Bd dimension:1 start:ax length:1 name:nil] withShape:@[@(bc), @1, @1] name:nil];
        MPSGraphTensor *lc = [g reshapeTensor:[g sliceTensor:Cd dimension:1 start:ax length:1 name:nil] withShape:@[@(bc), @1, @1] name:nil];
        MPSGraphTensor *ld = [g reshapeTensor:[g sliceTensor:Dd dimension:1 start:ax length:1 name:nil] withShape:@[@(bc), @1, @1] name:nil];
        MPSGraphTensor *nla = [g subtractionWithPrimaryTensor:c_one secondaryTensor:la name:nil];
        MPSGraphTensor *nlb = [g subtractionWithPrimaryTensor:c_one secondaryTensor:lb name:nil];
        MPSGraphTensor *nlc = [g subtractionWithPrimaryTensor:c_one secondaryTensor:lc name:nil];
        MPSGraphTensor *nld = [g subtractionWithPrimaryTensor:c_one secondaryTensor:ld name:nil];
        MPSGraphTensor *lalb = [g multiplicationWithPrimaryTensor:la secondaryTensor:lb name:nil];
        MPSGraphTensor *lcld = [g multiplicationWithPrimaryTensor:lc secondaryTensor:ld name:nil];

        // Exact s/p Hermite E0, E1, E2 [bc, 9, 1] and F0, F1, F2 [bc, 1, 9]
        MPSGraphTensor *E0 =
            [g additionWithPrimaryTensor:
                   [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:nla secondaryTensor:nlb name:nil]
                                secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:la secondaryTensor:nlb name:nil]
                                                                   secondaryTensor:pa_ax name:nil]
                                           name:nil]
                         secondaryTensor:
                   [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:nla secondaryTensor:lb name:nil]
                                                                   secondaryTensor:pb_ax name:nil]
                                secondaryTensor:[g multiplicationWithPrimaryTensor:lalb
                                                                   secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:pa_ax secondaryTensor:pb_ax name:nil]
                                                                                                secondaryTensor:inv_2gab name:nil]
                                                                              name:nil]
                                           name:nil]
                                    name:nil];
        MPSGraphTensor *E1 =
            [g multiplicationWithPrimaryTensor:inv_2gab
                               secondaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:la secondaryTensor:nlb name:nil]
                                                                                         secondaryTensor:[g multiplicationWithPrimaryTensor:nla secondaryTensor:lb name:nil]
                                                                                                    name:nil]
                                                            secondaryTensor:[g multiplicationWithPrimaryTensor:lalb
                                                                                               secondaryTensor:[g additionWithPrimaryTensor:pa_ax secondaryTensor:pb_ax name:nil]
                                                                                                          name:nil]
                                                                       name:nil]
                                          name:nil];
        MPSGraphTensor *E2 = [g multiplicationWithPrimaryTensor:lalb
                                                secondaryTensor:[g multiplicationWithPrimaryTensor:inv_2gab secondaryTensor:inv_2gab name:nil]
                                                           name:nil];

        MPSGraphTensor *F0 =
            [g additionWithPrimaryTensor:
                   [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:nlc secondaryTensor:nld name:nil]
                                secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:lc secondaryTensor:nld name:nil]
                                                                   secondaryTensor:qc_ax name:nil]
                                           name:nil]
                         secondaryTensor:
                   [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:nlc secondaryTensor:ld name:nil]
                                                                   secondaryTensor:qd_ax name:nil]
                                secondaryTensor:[g multiplicationWithPrimaryTensor:lcld
                                                                   secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:qc_ax secondaryTensor:qd_ax name:nil]
                                                                                                secondaryTensor:inv_2gcd name:nil]
                                                                              name:nil]
                                           name:nil]
                                    name:nil];
        MPSGraphTensor *F1 =
            [g multiplicationWithPrimaryTensor:inv_2gcd
                               secondaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:lc secondaryTensor:nld name:nil]
                                                                                         secondaryTensor:[g multiplicationWithPrimaryTensor:nlc secondaryTensor:ld name:nil]
                                                                                                    name:nil]
                                                            secondaryTensor:[g multiplicationWithPrimaryTensor:lcld
                                                                                               secondaryTensor:[g additionWithPrimaryTensor:qc_ax secondaryTensor:qd_ax name:nil]
                                                                                                          name:nil]
                                                                       name:nil]
                                          name:nil];
        MPSGraphTensor *F2 = [g multiplicationWithPrimaryTensor:lcld
                                                secondaryTensor:[g multiplicationWithPrimaryTensor:inv_2gcd secondaryTensor:inv_2gcd name:nil]
                                                           name:nil];

        W_ax[ax][0] = [g multiplicationWithPrimaryTensor:E0 secondaryTensor:F0 name:nil];
        W_ax[ax][1] = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:E1 secondaryTensor:F0 name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:E0 secondaryTensor:F1 name:nil]
                                                 name:nil];
        W_ax[ax][2] = [g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:E2 secondaryTensor:F0 name:nil]
                                                                   secondaryTensor:[g multiplicationWithPrimaryTensor:E1 secondaryTensor:F1 name:nil]
                                                                              name:nil]
                                   secondaryTensor:[g multiplicationWithPrimaryTensor:E0 secondaryTensor:F2 name:nil]
                                              name:nil];
        W_ax[ax][3] = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:E1 secondaryTensor:F2 name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:E2 secondaryTensor:F1 name:nil]
                                                 name:nil];
        W_ax[ax][4] = [g multiplicationWithPrimaryTensor:E2 secondaryTensor:F2 name:nil];
    }

    MPSGraphTensor *gsum = [g additionWithPrimaryTensor:gab secondaryTensor:gcd name:nil];
    MPSGraphTensor *gprod = [g multiplicationWithPrimaryTensor:gab secondaryTensor:gcd name:nil];
    MPSGraphTensor *rho = [g divisionWithPrimaryTensor:gprod secondaryTensor:gsum name:nil];
    MPSGraphTensor *pq2 =
        [g additionWithPrimaryTensor:
               [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:pq_ax[0] secondaryTensor:pq_ax[0] name:nil]
                            secondaryTensor:[g multiplicationWithPrimaryTensor:pq_ax[1] secondaryTensor:pq_ax[1] name:nil]
                                       name:nil]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:pq_ax[2] secondaryTensor:pq_ax[2] name:nil]
                                name:nil];
    MPSGraphTensor *T_val = [g multiplicationWithPrimaryTensor:rho secondaryTensor:pq2 name:nil];
    MPSGraphTensor *Fv[5], *r0[5];
    cvs_mpsg_boys(g, T_val, 4u, Fv);
    MPSGraphTensor *m2r = [g multiplicationWithPrimaryTensor:[g constantWithScalar:-2.0 dataType:MPSDataTypeFloat32]
                                             secondaryTensor:rho name:nil];
    MPSGraphTensor *pw = c_one;
    for (uint32_t m = 0u; m <= 4u; m++) {
        r0[m] = [g multiplicationWithPrimaryTensor:pw secondaryTensor:Fv[m] name:nil];
        if (m < 4u) pw = [g multiplicationWithPrimaryTensor:pw secondaryTensor:m2r name:nil];
    }
    // Note: since every basis function is s or p, lx+ly+lz <= 1 per bf => total L <= 4.
    // Axis-collapsed contraction handles any split of L <= 4 cleanly:
    // Use l_ax = 4, rem = 4? Wait: W_ax[0..4] for each axis can have non-zero entries up to 4
    // only when the other two axes are 0! To avoid exceeding r0[4], note for s/p:
    // tx + ty + tz <= 4, so contracting x with l_ax=2, y with l_ax=2, z with l_ax=2 misses (4,0,0)!
    // Instead, compute R_{t,u,v} via exact 3-step with mmax = 4 (safe clamp: terms with t+u+v > 4 have W=0!).
    // With 5-entry r0[0..4] extended with zeros to r0[0..8], Wx[k]*Wy[l]*Wz[m] is identically 0 whenever k+l+m > 4!
    MPSGraphTensor *c_zero = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *b1[5], *b2[5], *b3[5];
    // For any (tx, ty, tz) with tx+ty+tz <= 4:
    // Step X: produce b1[0..4] where b1[n] = sum_{t=0}^{4-n} Wx[t] * R^{(x)}_{t, n}
    {
        MPSGraphTensor *prev[5], *cur[5];
        for (uint32_t n_i = 0u; n_i <= 4u; n_i++) {
            b1[n_i] = [g multiplicationWithPrimaryTensor:W_ax[0][0] secondaryTensor:r0[n_i] name:nil];
            prev[n_i] = r0[n_i];
        }
        for (uint32_t n_i = 0u; n_i <= 3u; n_i++) {
            cur[n_i] = [g multiplicationWithPrimaryTensor:pq_ax[0] secondaryTensor:r0[n_i + 1u] name:nil];
            b1[n_i] = [g additionWithPrimaryTensor:b1[n_i]
                                   secondaryTensor:[g multiplicationWithPrimaryTensor:W_ax[0][1] secondaryTensor:cur[n_i] name:nil]
                                              name:nil];
        }
        cur[4] = c_zero;
        for (uint32_t k = 2u; k <= 4u; k++) {
            MPSGraphTensor *nxt[5];
            MPSGraphTensor *ckm1 = [g constantWithScalar:(double)(k - 1u) dataType:MPSDataTypeFloat32];
            for (uint32_t n_i = 0u; n_i <= 4u - k; n_i++) {
                nxt[n_i] = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:pq_ax[0] secondaryTensor:cur[n_i + 1u] name:nil]
                                        secondaryTensor:[g multiplicationWithPrimaryTensor:ckm1 secondaryTensor:prev[n_i + 1u] name:nil]
                                                   name:nil];
                b1[n_i] = [g additionWithPrimaryTensor:b1[n_i]
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:W_ax[0][k] secondaryTensor:nxt[n_i] name:nil]
                                                  name:nil];
            }
            for (uint32_t n_i = 4u - k + 1u; n_i <= 4u; n_i++) nxt[n_i] = c_zero;
            for (uint32_t n_i = 0u; n_i <= 4u; n_i++) { prev[n_i] = cur[n_i]; cur[n_i] = nxt[n_i]; }
        }
    }
    // Step Y: produce b2[0..4]
    {
        MPSGraphTensor *prev[5], *cur[5];
        for (uint32_t n_i = 0u; n_i <= 4u; n_i++) {
            b2[n_i] = [g multiplicationWithPrimaryTensor:W_ax[1][0] secondaryTensor:b1[n_i] name:nil];
            prev[n_i] = b1[n_i];
        }
        for (uint32_t n_i = 0u; n_i <= 3u; n_i++) {
            cur[n_i] = [g multiplicationWithPrimaryTensor:pq_ax[1] secondaryTensor:b1[n_i + 1u] name:nil];
            b2[n_i] = [g additionWithPrimaryTensor:b2[n_i]
                                   secondaryTensor:[g multiplicationWithPrimaryTensor:W_ax[1][1] secondaryTensor:cur[n_i] name:nil]
                                              name:nil];
        }
        cur[4] = c_zero;
        for (uint32_t k = 2u; k <= 4u; k++) {
            MPSGraphTensor *nxt[5];
            MPSGraphTensor *ckm1 = [g constantWithScalar:(double)(k - 1u) dataType:MPSDataTypeFloat32];
            for (uint32_t n_i = 0u; n_i <= 4u - k; n_i++) {
                nxt[n_i] = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:pq_ax[1] secondaryTensor:cur[n_i + 1u] name:nil]
                                        secondaryTensor:[g multiplicationWithPrimaryTensor:ckm1 secondaryTensor:prev[n_i + 1u] name:nil]
                                                   name:nil];
                b2[n_i] = [g additionWithPrimaryTensor:b2[n_i]
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:W_ax[1][k] secondaryTensor:nxt[n_i] name:nil]
                                                  name:nil];
            }
            for (uint32_t n_i = 4u - k + 1u; n_i <= 4u; n_i++) nxt[n_i] = c_zero;
            for (uint32_t n_i = 0u; n_i <= 4u; n_i++) { prev[n_i] = cur[n_i]; cur[n_i] = nxt[n_i]; }
        }
    }
    // Step Z: produce b3[0]
    cvs_mpsg_axis_contract(g, 4u, 0u, pq_ax[2], W_ax[2], b2, b3);

    MPSGraphTensor *pref =
        [g multiplicationWithPrimaryTensor:
               [g divisionWithPrimaryTensor:[g constantWithScalar:CVS_TWO_PI_5_2 dataType:MPSDataTypeFloat32]
                            secondaryTensor:[g multiplicationWithPrimaryTensor:gprod
                                                               secondaryTensor:[g squareRootWithTensor:gsum name:nil]
                                                                          name:nil]
                                       name:nil]
                           secondaryTensor:[g multiplicationWithPrimaryTensor:cc_ab secondaryTensor:cc_cd name:nil]
                                      name:nil];
    MPSGraphTensor *eri_out =
        [g reshapeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:pref secondaryTensor:b3[0] name:nil]
                                              axes:@[@1, @2] name:nil]
               withShape:@[@(bc)] name:nil];

    MPSGraphCompilationDescriptor *cd1 = [[MPSGraphCompilationDescriptor alloc] init];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphCompilationDescriptor *cd0 = [[MPSGraphCompilationDescriptor alloc] init];
    cd0.optimizationLevel = MPSGraphOptimizationLevel0;
    MPSGraphExecutionDescriptor *ed1 = [[MPSGraphExecutionDescriptor alloc] init];
    ed1.compilationDescriptor = cd1;
    MPSGraphExecutionDescriptor *ed0 = [[MPSGraphExecutionDescriptor alloc] init];
    ed0.compilationDescriptor = cd0;
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_cvs_dev];
    NSDictionary *tfeeds = @{
        t_q : [[MPSGraphShapedType alloc] initWithShape:@[@(bc), @4] dataType:MPSDataTypeInt32],
        t_xyz : [[MPSGraphShapedType alloc] initWithShape:@[@(n), @3] dataType:MPSDataTypeFloat32],
        t_a : [[MPSGraphShapedType alloc] initWithShape:@[@(n), @3] dataType:MPSDataTypeFloat32],
        t_c : [[MPSGraphShapedType alloc] initWithShape:@[@(n), @3] dataType:MPSDataTypeFloat32],
        t_dir : [[MPSGraphShapedType alloc] initWithShape:@[@(n), @3] dataType:MPSDataTypeFloat32],
    };
    MPSGraphExecutable *ex1 = [g compileWithDevice:mdev feeds:tfeeds targetTensors:@[ eri_out ] targetOperations:nil compilationDescriptor:cd1];
    MPSGraphExecutable *ex0 = [g compileWithDevice:mdev feeds:tfeeds targetTensors:@[ eri_out ] targetOperations:nil compilationDescriptor:cd0];
    if (!ex1 || !ex0) return 0;

    st->mg_graph = g;
    st->mg_in0 = t_q; st->mg_in1 = t_xyz; st->mg_in2 = t_a; st->mg_in3 = t_c; st->mg_in4 = t_dir;
    st->mg_out0 = eri_out;
    st->mg_ed_l1 = ed1; st->mg_ed_l0 = ed0;
    st->mg_ex_l1 = ex1; st->mg_ex_l0 = ex0;
    return 1;
}

static bm_status run_mpsg_eri(chem_vs_state *st, cvs_cand c)
{
    const uint32_t n = st->mol.basis.n_bf;
    const uint32_t nq = st->erip.n_quartets;
    const uint32_t bc = st->mpsg_chunk;
    MPSGraphTensorData *td_xyz = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_bf_xyz shape:@[@(n), @3] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_a = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_bf_a shape:@[@(n), @3] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_c = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_bf_c shape:@[@(n), @3] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_dir = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_bf_dir shape:@[@(n), @3] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_q = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_q_blk shape:@[@(bc), @4] dataType:MPSDataTypeInt32];
    MPSGraphTensorData *td_o = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_eri_blk shape:@[@(bc)] dataType:MPSDataTypeFloat32];

    for (uint32_t q0 = 0u; q0 < nq; q0 += bc) {
        uint32_t cur = (nq - q0 > bc) ? bc : (nq - q0);
        memcpy(st->mg_q_blk.contents, st->b_quartets + (size_t)q0 * 4u, (size_t)cur * 16u);
        if (cur < bc) {
            memset((uint32_t *)st->mg_q_blk.contents + (size_t)cur * 4u, 0,
                   (size_t)(bc - cur) * 16u);
        }
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_cvs_q];
        if (!mcb) return BM_ERR_METAL;
        if (c == CC_MPSG_EX_L1 || c == CC_MPSG_EX_L0) {
            MPSGraphExecutable *ex = (c == CC_MPSG_EX_L1) ? st->mg_ex_l1 : st->mg_ex_l0;
            NSMutableArray<MPSGraphTensorData *> *inArr = [NSMutableArray arrayWithCapacity:5];
            for (MPSGraphTensor *ft in ex.feedTensors) {
                if (ft == st->mg_in0) [inArr addObject:td_q];
                else if (ft == st->mg_in1) [inArr addObject:td_xyz];
                else if (ft == st->mg_in2) [inArr addObject:td_a];
                else if (ft == st->mg_in3) [inArr addObject:td_c];
                else [inArr addObject:td_dir];
            }
            [ex encodeToCommandBuffer:mcb inputsArray:inArr resultsArray:@[ td_o ] executionDescriptor:nil];
        } else {
            NSDictionary *feeds = @{
                st->mg_in0 : td_q, st->mg_in1 : td_xyz, st->mg_in2 : td_a,
                st->mg_in3 : td_c, st->mg_in4 : td_dir,
            };
            [st->mg_graph encodeToCommandBuffer:mcb
                                          feeds:feeds
                               targetOperations:nil
                              resultsDictionary:@{ st->mg_out0 : td_o }
                            executionDescriptor:(c == CC_MPSG_L1 ? st->mg_ed_l1 : st->mg_ed_l0)];
        }
        bm_status ws = cvs_wait_mps_cb(mcb);
        if (ws != BM_OK) return ws;
        memcpy(st->b_eri_out + q0, st->mg_eri_blk.contents, (size_t)cur * 4u);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Strict Verification Helpers & Execution Dispatchers (info = NULL in timed!)
// ---------------------------------------------------------------------------

static void cvs_check_f32_strict(const float *got, const double *ref, size_t n,
                                 double max_rel_l2, int *pass_out,
                                 double *rel_out)
{
    double e2 = 0.0, r2 = 0.0;
    int nonfin = 0;
    for (size_t i = 0u; i < n; i++) {
        float g = got[i];
        if (!isfinite(g)) {
            nonfin = 1;
            break;
        }
        double d = (double)g - ref[i];
        e2 += d * d;
        r2 += ref[i] * ref[i];
    }
    if (nonfin) {
        *pass_out = 0;
        *rel_out = NAN;
        return;
    }
    double denom = sqrt(r2);
    double rel = denom > 1.0e-12 ? (sqrt(e2) / denom) : sqrt(e2);
    *rel_out = rel;
    *pass_out = (isfinite(rel) && rel <= max_rel_l2) ? 1 : 0;
}

static bm_status run_ours_once(chem_vs_state *st)
{
    // info MUST be NULL inside timed paths!
    switch (st->kind) {
    case CVS_HETERO_ONE_ELECTRON:
        return bm_gpu_chem_one_electron_f32(
            st->eng, (__bridge void *)st->o_atoms, (__bridge void *)st->o_sgeom,
            (__bridge void *)st->o_smeta, (__bridge void *)st->o_prims,
            (__bridge void *)st->o_s_out, (__bridge void *)st->o_t_out,
            (__bridge void *)st->o_v_out, &st->oep, NULL);
    case CVS_HETERO_ERI_QUARTETS:
        return bm_gpu_chem_eri_f32(
            st->eng, (__bridge void *)st->o_sgeom, (__bridge void *)st->o_smeta,
            (__bridge void *)st->o_prims, (__bridge void *)st->o_quartets,
            (__bridge void *)st->o_eri_out, &st->erip, NULL);
    case CVS_HETERO_FOCK_BUILD:
    case CVS_GPU_FOCK_BUILD:
        return bm_gpu_chem_fock_build_f32(
            st->eng, (__bridge void *)st->o_sgeom, (__bridge void *)st->o_smeta,
            (__bridge void *)st->o_prims, (__bridge void *)st->o_dens_in,
            (__bridge void *)st->o_j_out, (__bridge void *)st->o_k_out,
            &st->fp, NULL);
    case CVS_GPU_RHF_SCF:
        return bm_gpu_chem_rhf_scf_f32(
            st->eng, (__bridge void *)st->o_atoms, (__bridge void *)st->o_sgeom,
            (__bridge void *)st->o_smeta, (__bridge void *)st->o_prims,
            (__bridge void *)st->o_p_out, (__bridge void *)st->o_f_out,
            (__bridge void *)st->o_eps_out, (__bridge void *)st->o_c_out,
            (__bridge void *)st->o_en_out, &st->scfp, NULL);
    case CVS_HETERO_DFT_XC:
        return bm_gpu_chem_dft_xc_f32(
            st->eng, (__bridge void *)st->o_sgeom, (__bridge void *)st->o_smeta,
            (__bridge void *)st->o_prims, (__bridge void *)st->o_grid,
            (__bridge void *)st->o_dens_in, (__bridge void *)st->o_vxc_out,
            (__bridge void *)st->o_exc_out, &st->dftp, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base_cand(chem_vs_state *st, cvs_cand c)
{
    if (cvs_is_mpsg(c)) {
        if (st->kind == CVS_HETERO_DFT_XC) return run_mpsg_dft(st, c);
        if (st->kind == CVS_HETERO_ERI_QUARTETS) return run_mpsg_eri(st, c);
        return BM_ERR_UNSUPPORTED;
    }
    switch (st->kind) {
    case CVS_HETERO_ONE_ELECTRON:
        base_one_electron_cpu(st, st->b_atoms, st->b_sgeom, st->b_smeta,
                              st->b_prims, st->b_s_out, st->b_t_out,
                              st->b_v_out, c == CC_VFORCE_10C);
        return BM_OK;
    case CVS_HETERO_ERI_QUARTETS:
        base_eri_cpu(st, c == CC_VFORCE_10C);
        return BM_OK;
    case CVS_HETERO_FOCK_BUILD:
    case CVS_GPU_FOCK_BUILD:
        base_fock_cpu(st, c == CC_VFORCE_10C);
        return BM_OK;
    case CVS_GPU_RHF_SCF:
        return base_rhf_scf(st, c == CC_LAPACK_VFORCE_10C, c == CC_MPS_LAPACK);
    case CVS_HETERO_DFT_XC:
        base_dft_pbe_cpu(st, c == CC_CBLAS_VFORCE_10C);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static const char *cvs_cand_name(cvs_cand c)
{
    switch (c) {
    case CC_GCD_10C: return "gcd.10c";
    case CC_VFORCE_10C: return "vforce.10c";
    case CC_CBLAS_VFORCE_10C: return "cblas+vforce.10c";
    case CC_CBLAS_GCD_10C: return "cblas+gcd.10c";
    case CC_LAPACK_10C: return "lapack+cblas.10c";
    case CC_LAPACK_VFORCE_10C: return "lapack+vforce.10c";
    case CC_MPS_LAPACK: return "mps+lapack.ev";
    case CC_MPSG_L1: return "mpsg.L1.ev";
    case CC_MPSG_L0: return "mpsg.L0.ev";
    case CC_MPSG_EX_L1: return "mpsg.exL1.ev";
    case CC_MPSG_EX_L0: return "mpsg.exL0.ev";
    }
    return "unknown";
}

static bm_status cvs_sample(void *ptr, int side, uint32_t calls, uint64_t *ns)
{
    chem_vs_state *st = (chem_vs_state *)ptr;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status ms = (side == VS_OURS) ? run_ours_once(st)
                                         : run_base_cand(st, st->base_cand);
        if (ms != BM_OK) return ms;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// Helper: generate realistic core-guess molecular density P[n, n]
static int cvs_make_density(const cvs_mol *m, float *P_out)
{
    const uint32_t n = m->basis.n_bf;
    const size_t nn = (size_t)n * n;
    const uint32_t n_occ = m->n_electrons / 2u;
    float *S = (float *)malloc(nn * sizeof(float));
    float *T = (float *)malloc(nn * sizeof(float));
    float *V = (float *)malloc(nn * sizeof(float));
    float *H = (float *)malloc(nn * sizeof(float));
    float *X = (float *)malloc(nn * sizeof(float));
    float *Us = (float *)malloc(nn * sizeof(float));
    float *W1 = (float *)malloc(nn * sizeof(float));
    float *W2 = (float *)malloc(nn * sizeof(float));
    float *C = (float *)malloc(nn * sizeof(float));
    float *ev = (float *)malloc(n * sizeof(float));
    __LAPACK_int ln = (__LAPACK_int)n;
    __LAPACK_int lw = 1 + 6 * ln + 2 * ln * ln;
    __LAPACK_int liw = 3 + 5 * ln;
    float *wk = (float *)malloc((size_t)lw * sizeof(float));
    __LAPACK_int *iwk = (__LAPACK_int *)malloc((size_t)liw * sizeof(__LAPACK_int));
    int ok = (S && T && V && H && X && Us && W1 && W2 && C && ev && wk && iwk);
    if (!ok) goto done;

    bm_chem_one_electron_params oep = {m->basis, 0u, 0u};
    if (bm_cpu_chem_one_electron_f32(m->atoms, m->sgeom, m->smeta, m->prims,
                                     S, T, V, &oep, NULL) != BM_OK) {
        ok = 0; goto done;
    }
    for (size_t i = 0u; i < nn; i++) H[i] = T[i] + V[i];
    __LAPACK_int linfo = 0;
    ssyevd_("V", "L", &ln, S, &ln, ev, wk, &lw, iwk, &liw, &linfo);
    if (linfo != 0) { ok = 0; goto done; }
    for (uint32_t k = 0u; k < n; k++) {
        float isq = 1.0f / sqrtf(ev[k] > 1e-6f ? ev[k] : 1e-6f);
        for (uint32_t i = 0u; i < n; i++) Us[(size_t)k * n + i] = S[(size_t)k * n + i] * isq;
    }
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)n, (int)n, (int)n,
                1.0f, Us, (int)n, S, (int)n, 0.0f, X, (int)n);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n, (int)n,
                1.0f, H, (int)n, X, (int)n, 0.0f, W1, (int)n);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n, (int)n,
                1.0f, X, (int)n, W1, (int)n, 0.0f, W2, (int)n);
    ssyevd_("V", "L", &ln, W2, &ln, ev, wk, &lw, iwk, &liw, &linfo);
    if (linfo != 0) { ok = 0; goto done; }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n, (int)n, (int)n,
                1.0f, X, (int)n, W2, (int)n, 0.0f, C, (int)n);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n, (int)n,
                (int)n_occ, 2.0f, C, (int)n, C, (int)n, 0.0f, P_out, (int)n);
done:
    free(S); free(T); free(V); free(H); free(X); free(Us);
    free(W1); free(W2); free(C); free(ev); free(wk); free(iwk);
    return ok;
}

// ---------------------------------------------------------------------------
// Public Entry Point: vs_chem_prepare
// ---------------------------------------------------------------------------

bm_status vs_chem_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size)
{
    @autoreleasepool {
        if (!request || !pair || !request->name) return BM_ERR_ARG;
        memset(pair, 0, sizeof *pair);

        cvs_kind kind;
        int want_dims = 1;
        if (strcmp(request->name, "chem.hetero.one_electron.f32") == 0) {
            kind = CVS_HETERO_ONE_ELECTRON;
            want_dims = 1;
        } else if (strcmp(request->name, "chem.hetero.eri_quartets.f32") == 0) {
            kind = CVS_HETERO_ERI_QUARTETS;
            want_dims = 1;
        } else if (strcmp(request->name, "chem.hetero.fock_build.f32") == 0) {
            kind = CVS_HETERO_FOCK_BUILD;
            want_dims = 1;
        } else if (strcmp(request->name, "gpu.chem.fock_build.f32") == 0) {
            kind = CVS_GPU_FOCK_BUILD;
            want_dims = 1;
        } else if (strcmp(request->name, "gpu.chem.rhf_scf.f32") == 0) {
            kind = CVS_GPU_RHF_SCF;
            want_dims = 2;
        } else if (strcmp(request->name, "chem.hetero.dft_xc.f32") == 0) {
            kind = CVS_HETERO_DFT_XC;
            want_dims = 2;
        } else {
            snprintf(message, message_size, "unknown chem case %s", request->name);
            return BM_ERR_ARG;
        }

        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s expects %d dimension(s)",
                     request->name, want_dims);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0ull ||
                request->dims[i] > (uint64_t)UINT32_MAX - 1ull) {
                snprintf(message, message_size,
                         "dimension %d out of uint32 range", i);
                return BM_ERR_RANGE;
            }
        }
        const uint32_t d0 = (uint32_t)request->dims[0];
        const uint32_t d1 = (want_dims == 2) ? (uint32_t)request->dims[1] : 1u;

        // Domain bounds & strict <= 6 GiB working-set RAM cap before any alloc
        uint64_t est_bytes = 0ull;
        uint32_t mol_nbf = 0u;
        if (kind == CVS_HETERO_ONE_ELECTRON) {
            if (d0 > BM_CHEM_MAX_BF) {
                snprintf(message, message_size, "N_bf %u exceeds max %u", d0,
                         BM_CHEM_MAX_BF);
                return BM_ERR_RANGE;
            }
            mol_nbf = d0;
            est_bytes = (uint64_t)d0 * (uint64_t)d0 * 64ull + 16777216ull;
        } else if (kind == CVS_HETERO_ERI_QUARTETS) {
            if (d0 > CVS_MAX_QUARTETS) {
                snprintf(message, message_size, "N_quartets %u exceeds max %u",
                         d0, CVS_MAX_QUARTETS);
                return BM_ERR_RANGE;
            }
            mol_nbf = 28u; // 4-water cluster (s + p shells)
            est_bytes = (uint64_t)d0 * 64ull + 67108864ull;
        } else if (kind == CVS_HETERO_FOCK_BUILD || kind == CVS_GPU_FOCK_BUILD) {
            if (d0 > BM_CHEM_MAX_BF) {
                snprintf(message, message_size, "N_bf %u exceeds max %u", d0,
                         BM_CHEM_MAX_BF);
                return BM_ERR_RANGE;
            }
            mol_nbf = d0;
            est_bytes = (uint64_t)d0 * (uint64_t)d0 * 1024ull + 33554432ull;
        } else if (kind == CVS_GPU_RHF_SCF) {
            if (d0 > BM_CHEM_MAX_SCF_BF || d1 > BM_CHEM_MAX_SCF_ITERS) {
                snprintf(message, message_size,
                         "SCF dims %ux%u exceed max %ux%u", d0, d1,
                         BM_CHEM_MAX_SCF_BF, BM_CHEM_MAX_SCF_ITERS);
                return BM_ERR_RANGE;
            }
            mol_nbf = d0;
            est_bytes = (uint64_t)d0 * (uint64_t)d0 * 2048ull + 67108864ull;
        } else {
            // CVS_HETERO_DFT_XC: d0 = N_grid, d1 = N_bf
            if (d0 > CVS_MAX_GRID || d1 > BM_CHEM_MAX_BF) {
                snprintf(message, message_size,
                         "DFT dims %ux%u exceed max %ux%u", d0, d1,
                         CVS_MAX_GRID, BM_CHEM_MAX_BF);
                return BM_ERR_RANGE;
            }
            mol_nbf = d1;
            est_bytes = (uint64_t)d0 * 64ull +
                        (uint64_t)d1 * (uint64_t)d1 * 128ull +
                        (uint64_t)CVS_MPSG_DFT_CHUNK * (uint64_t)d1 * 64ull +
                        67108864ull;
        }
        if (est_bytes > CVS_MAX_RAM_BYTES) {
            snprintf(message, message_size,
                     "requested size exceeds 6 GiB memory cap");
            return BM_ERR_RANGE;
        }

        bm_status ms = cvs_open_metal(message, message_size);
        if (ms != BM_OK) return ms;

        chem_vs_state *st = (chem_vs_state *)calloc(1u, sizeof *st);
        if (!st) return BM_ERR_MEMORY;
        st->kind = kind;
        st->dim0 = d0;
        st->dim1 = d1;

        const bm_chem_mode mode =
            (kind == CVS_GPU_FOCK_BUILD || kind == CVS_GPU_RHF_SCF)
                ? BM_CHEM_GPU
                : BM_CHEM_HETERO;
        ms = bm_gpu_chem_create((__bridge void *)g_cvs_dev,
                                (__bridge void *)g_cvs_q, mode, &st->eng,
                                message, message_size);
        if (ms != BM_OK) {
            cvs_release(st);
            return ms;
        }

        if (!cvs_make_water_cluster(mol_nbf, &st->mol)) {
            cvs_release(st);
            return BM_ERR_MEMORY;
        }

        const bm_chem_basis_desc *b = &st->mol.basis;
        const uint32_t n = b->n_bf;
        const size_t nn = (size_t)n * n;
        const size_t ab = (size_t)b->n_atoms * 16u;
        const size_t sb = (size_t)b->n_shells * 16u;
        const size_t pb = (size_t)b->n_prims * 8u;
        const size_t mb = nn * 4u;

        // Independent host copies of basis arrays for BASE
        st->b_atoms = (float *)malloc(ab);
        st->b_sgeom = (float *)malloc(sb);
        st->b_smeta = (uint32_t *)malloc(sb);
        st->b_prims = (float *)malloc(pb);
        st->o_atoms = cvs_alloc_shared(ab);
        st->o_sgeom = cvs_alloc_shared(sb);
        st->o_smeta = cvs_alloc_shared(sb);
        st->o_prims = cvs_alloc_shared(pb);
        st->sc_vf = (float *)malloc((size_t)CVS_CPU_THREADS * CVS_VFORCE_CHUNK *
                                    16u * sizeof(float));
        if (!st->b_atoms || !st->b_sgeom || !st->b_smeta || !st->b_prims ||
            !st->o_atoms || !st->o_sgeom || !st->o_smeta || !st->o_prims ||
            !st->sc_vf) {
            cvs_release(st);
            return BM_ERR_MEMORY;
        }
        memcpy(st->b_atoms, st->mol.atoms, ab);
        memcpy(st->b_sgeom, st->mol.sgeom, sb);
        memcpy(st->b_smeta, st->mol.smeta, sb);
        memcpy(st->b_prims, st->mol.prims, pb);
        memcpy(st->o_atoms.contents, st->mol.atoms, ab);
        memcpy(st->o_sgeom.contents, st->mol.sgeom, sb);
        memcpy(st->o_smeta.contents, st->mol.smeta, sb);
        memcpy(st->o_prims.contents, st->mol.prims, pb);

        double *ref0 = NULL, *ref1 = NULL, *ref2 = NULL;
        double ref_s0 = 0.0, ref_s1 = 0.0;

        if (kind == CVS_HETERO_ONE_ELECTRON) {
            st->oep = (bm_chem_one_electron_params){*b, 0u, 0u};
            st->o_s_out = cvs_alloc_shared(mb);
            st->o_t_out = cvs_alloc_shared(mb);
            st->o_v_out = cvs_alloc_shared(mb);
            st->b_s_out = (float *)malloc(mb);
            st->b_t_out = (float *)malloc(mb);
            st->b_v_out = (float *)malloc(mb);
            ref0 = (double *)malloc(nn * sizeof(double));
            ref1 = (double *)malloc(nn * sizeof(double));
            ref2 = (double *)malloc(nn * sizeof(double));
            if (!st->o_s_out || !st->o_t_out || !st->o_v_out || !st->b_s_out ||
                !st->b_t_out || !st->b_v_out || !ref0 || !ref1 || !ref2) {
                free(ref0); free(ref1); free(ref2); cvs_release(st);
                return BM_ERR_MEMORY;
            }
            cvs_ref_one_electron_f64(&st->mol, ref0, ref1, ref2);
        } else if (kind == CVS_HETERO_ERI_QUARTETS) {
            const uint32_t nq = d0;
            const uint32_t n_up = (n * (n + 1u)) / 2u;
            st->erip = (bm_chem_eri_params){*b, nq, 0.0f, 0u, 0u};
            st->b_quartets = (uint32_t *)malloc((size_t)nq * 16u);
            st->b_eri_out = (float *)malloc((size_t)nq * 4u);
            st->o_quartets = cvs_alloc_shared((size_t)nq * 16u);
            st->o_eri_out = cvs_alloc_shared((size_t)nq * 4u);
            st->sc_pairs = (cvs_bfpair_f *)calloc(n_up, sizeof(cvs_bfpair_f));
            st->sc_sym_map = (uint32_t *)malloc(nn * sizeof(uint32_t));
            ref0 = (double *)malloc((size_t)nq * sizeof(double));
            if (!st->b_quartets || !st->b_eri_out || !st->o_quartets ||
                !st->o_eri_out || !st->sc_pairs || !st->sc_sym_map || !ref0) {
                free(ref0); cvs_release(st); return BM_ERR_MEMORY;
            }
            // Generate spatially local, chemically non-trivial s/p quartets
            dispatch_apply(
                CVS_CPU_THREADS,
                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                ^(size_t tid) {
                    const uint32_t lo = (uint32_t)(((uint64_t)nq * tid) / CVS_CPU_THREADS);
                    const uint32_t hi = (uint32_t)(((uint64_t)nq * (tid + 1u)) / CVS_CPU_THREADS);
                    uint64_t rng = 0x138E4101ull ^ (tid * 0x9E3779B97F4A7C15ull);
                    for (uint32_t q = lo; q < hi; q++) {
                        // Pick bra on one water molecule (7 bf) and ket on any water
                        uint32_t wm1 = (uint32_t)(cvs_sm64(&rng) % 4u);
                        uint32_t wm2 = (uint32_t)(cvs_sm64(&rng) % 4u);
                        uint32_t a = wm1 * 7u + (uint32_t)(cvs_sm64(&rng) % 7u);
                        uint32_t b_i = wm1 * 7u + (uint32_t)(cvs_sm64(&rng) % 7u);
                        uint32_t c_i = wm2 * 7u + (uint32_t)(cvs_sm64(&rng) % 7u);
                        uint32_t d_i = wm2 * 7u + (uint32_t)(cvs_sm64(&rng) % 7u);
                        st->b_quartets[4u * q + 0u] = a;
                        st->b_quartets[4u * q + 1u] = b_i;
                        st->b_quartets[4u * q + 2u] = c_i;
                        st->b_quartets[4u * q + 3u] = d_i;
                    }
                });
            memcpy(st->o_quartets.contents, st->b_quartets, (size_t)nq * 16u);
            if (!cvs_ref_eri_f64(&st->mol, st->b_quartets, nq, ref0)) {
                free(ref0); cvs_release(st); return BM_ERR_MEMORY;
            }
            st->has_mpsg = cvs_build_mpsg_eri(st);
        } else if (kind == CVS_HETERO_FOCK_BUILD || kind == CVS_GPU_FOCK_BUILD) {
            const uint32_t n_up = (n * (n + 1u)) / 2u;
            st->fp = (bm_chem_fock_params){*b, 1.0e-7f, 0u, 0u};
            st->b_dens_in = (float *)malloc(mb);
            st->b_j_out = (float *)malloc(mb);
            st->b_k_out = (float *)malloc(mb);
            st->o_dens_in = cvs_alloc_shared(mb);
            st->o_j_out = cvs_alloc_shared(mb);
            st->o_k_out = cvs_alloc_shared(mb);
            st->sc_pairs = (cvs_bfpair_f *)calloc(n_up, sizeof(cvs_bfpair_f));
            st->sc_sym_map = (uint32_t *)malloc(nn * sizeof(uint32_t));
            st->sc_sym_list = (uint32_t *)malloc(n_up * sizeof(uint32_t));
            st->sc_psym = (float *)malloc(n_up * sizeof(float));
            st->sc_roff = (uint32_t *)calloc((size_t)n + 1u, sizeof(uint32_t));
            st->sc_rnbr = (uint32_t *)malloc((size_t)n_up * 2u * sizeof(uint32_t));
            st->sc_rpidx = (uint32_t *)malloc((size_t)n_up * 2u * sizeof(uint32_t));
            st->sc_rcur = (uint32_t *)malloc(n * sizeof(uint32_t));
            ref0 = (double *)malloc(nn * sizeof(double));
            ref1 = (double *)malloc(nn * sizeof(double));
            if (!st->b_dens_in || !st->b_j_out || !st->b_k_out ||
                !st->o_dens_in || !st->o_j_out || !st->o_k_out ||
                !st->sc_pairs || !st->sc_sym_map || !st->sc_sym_list ||
                !st->sc_psym || !st->sc_roff || !st->sc_rnbr || !st->sc_rpidx ||
                !st->sc_rcur || !ref0 || !ref1) {
                free(ref0); free(ref1); cvs_release(st); return BM_ERR_MEMORY;
            }
            if (!cvs_make_density(&st->mol, st->b_dens_in)) {
                free(ref0); free(ref1); cvs_release(st); return BM_ERR_MEMORY;
            }
            memcpy(st->o_dens_in.contents, st->b_dens_in, mb);
            if (!cvs_ref_fock_f64(&st->mol, st->b_dens_in, 1.0e-7, ref0, ref1)) {
                free(ref0); free(ref1); cvs_release(st); return BM_ERR_MEMORY;
            }
        } else if (kind == CVS_GPU_RHF_SCF) {
            const uint32_t n_up = (n * (n + 1u)) / 2u;
            const uint32_t diis_cap = 8u;
            st->scfp = (bm_chem_rhf_scf_params){
                *b, st->mol.n_electrons, d1, diis_cap, 1.0e-5f, 1.0e-4f,
                1.0e-7f, 0u, 0u};
            st->o_p_out = cvs_alloc_shared(mb);
            st->o_f_out = cvs_alloc_shared(mb);
            st->o_eps_out = cvs_alloc_shared((size_t)n * 4u);
            st->o_c_out = cvs_alloc_shared(mb);
            st->o_en_out = cvs_alloc_shared(64u);
            st->b_p_out = (float *)malloc(mb);
            st->b_f_out = (float *)malloc(mb);
            st->b_eps_out = (float *)malloc((size_t)n * 4u);
            st->b_c_out = (float *)malloc(mb);
            st->b_en_out = (float *)malloc(16u);
            st->sc_pairs = (cvs_bfpair_f *)calloc(n_up, sizeof(cvs_bfpair_f));
            st->sc_sym_map = (uint32_t *)malloc(nn * sizeof(uint32_t));
            st->sc_sym_list = (uint32_t *)malloc(n_up * sizeof(uint32_t));
            st->sc_psym = (float *)malloc(n_up * sizeof(float));
            st->sc_roff = (uint32_t *)calloc((size_t)n + 1u, sizeof(uint32_t));
            st->sc_rnbr = (uint32_t *)malloc((size_t)n_up * 2u * sizeof(uint32_t));
            st->sc_rpidx = (uint32_t *)malloc((size_t)n_up * 2u * sizeof(uint32_t));
            st->sc_rcur = (uint32_t *)malloc(n * sizeof(uint32_t));
            st->sc_S = (float *)malloc(mb);
            st->sc_T = (float *)malloc(mb);
            st->sc_V = (float *)malloc(mb);
            st->sc_H = (float *)malloc(mb);
            st->sc_X = (float *)malloc(mb);
            st->sc_U = (float *)malloc(mb);
            st->sc_Us = (float *)malloc(mb);
            st->sc_W1 = (float *)malloc(mb);
            st->sc_W2 = (float *)malloc(mb);
            st->sc_J = (float *)malloc(mb);
            st->sc_K = (float *)malloc(mb);
            st->sc_Rao = (float *)malloc(mb);
            st->sc_Fuse = (float *)malloc(mb);
            st->sc_dF = (float *)malloc(diis_cap * mb);
            st->sc_dE = (float *)malloc(diis_cap * mb);
            __LAPACK_int ln = (__LAPACK_int)n;
            st->sc_lwork = 1 + 6 * ln + 2 * ln * ln;
            st->sc_liwork = 3 + 5 * ln;
            st->sc_swork = (float *)malloc((size_t)st->sc_lwork * sizeof(float));
            st->sc_iwork = (__LAPACK_int *)malloc((size_t)st->sc_liwork * sizeof(__LAPACK_int));
            st->mps_A = cvs_alloc_shared(mb);
            st->mps_B = cvs_alloc_shared(mb);
            st->mps_C = cvs_alloc_shared(mb);
            st->mps_mm_nn = [[MPSMatrixMultiplication alloc] initWithDevice:g_cvs_dev
                                                              transposeLeft:NO
                                                             transposeRight:NO
                                                                 resultRows:n
                                                              resultColumns:n
                                                            interiorColumns:n
                                                                      alpha:1.0
                                                                       beta:0.0];
            st->mps_mm_nt = [[MPSMatrixMultiplication alloc] initWithDevice:g_cvs_dev
                                                              transposeLeft:NO
                                                             transposeRight:YES
                                                                 resultRows:n
                                                              resultColumns:n
                                                            interiorColumns:n
                                                                      alpha:1.0
                                                                       beta:0.0];
            ref0 = (double *)malloc(nn * sizeof(double));
            ref1 = (double *)malloc(nn * sizeof(double));
            if (!st->o_p_out || !st->o_f_out || !st->o_eps_out || !st->o_c_out ||
                !st->o_en_out || !st->b_p_out || !st->b_f_out || !st->b_eps_out ||
                !st->b_c_out || !st->b_en_out || !st->sc_pairs ||
                !st->sc_sym_map || !st->sc_sym_list || !st->sc_psym ||
                !st->sc_roff || !st->sc_rnbr || !st->sc_rpidx || !st->sc_rcur ||
                !st->sc_S || !st->sc_T || !st->sc_V || !st->sc_H || !st->sc_X ||
                !st->sc_U || !st->sc_Us || !st->sc_W1 || !st->sc_W2 ||
                !st->sc_J || !st->sc_K || !st->sc_Rao || !st->sc_Fuse ||
                !st->sc_dF || !st->sc_dE || !st->sc_swork || !st->sc_iwork ||
                !st->mps_A || !st->mps_B || !st->mps_C || !st->mps_mm_nn ||
                !st->mps_mm_nt || !ref0 || !ref1) {
                free(ref0); free(ref1); cvs_release(st); return BM_ERR_MEMORY;
            }
            if (!cvs_ref_rhf_scf_f64(&st->mol, d1, 1.0e-5, 1.0e-4, 1.0e-7,
                                     ref0, ref1, &ref_s0)) {
                free(ref0); free(ref1); cvs_release(st); return BM_ERR_MEMORY;
            }
        } else {
            // CVS_HETERO_DFT_XC: d0 = N_grid, d1 = N_bf
            const uint32_t ng = d0;
            st->dftp = (bm_chem_dft_xc_params){
                *b, ng, BM_CHEM_XC_PBE, 1.0e-10f, 0u, 0u};
            st->b_grid = (float *)malloc((size_t)ng * 16u);
            st->b_dens_in = (float *)malloc(mb);
            st->b_vxc_out = (float *)malloc(mb);
            st->b_exc_out = (float *)malloc(8u);
            st->o_grid = cvs_alloc_shared((size_t)ng * 16u);
            st->o_dens_in = cvs_alloc_shared(mb);
            st->o_vxc_out = cvs_alloc_shared(mb);
            st->o_exc_out = cvs_alloc_shared(64u);
            const size_t cn = (size_t)CVS_DFT_CHUNK * n * sizeof(float);
            st->sc_phi = (float *)malloc(cn);
            st->sc_dpx = (float *)malloc(cn);
            st->sc_dpy = (float *)malloc(cn);
            st->sc_dpz = (float *)malloc(cn);
            st->sc_U_dft = (float *)malloc(cn);
            st->sc_W_dft = (float *)malloc(cn);
            st->sc_M_dft = (float *)malloc(mb);
            st->sc_dft_vf = (float *)malloc((size_t)CVS_CPU_THREADS *
                                            CVS_DFT_CHUNK * 4u * sizeof(float));
            ref0 = (double *)malloc(nn * sizeof(double));
            if (!st->b_grid || !st->b_dens_in || !st->b_vxc_out ||
                !st->b_exc_out || !st->o_grid || !st->o_dens_in ||
                !st->o_vxc_out || !st->o_exc_out || !st->sc_phi ||
                !st->sc_dpx || !st->sc_dpy || !st->sc_dpz || !st->sc_U_dft ||
                !st->sc_W_dft || !st->sc_M_dft || !st->sc_dft_vf || !ref0) {
                free(ref0); cvs_release(st); return BM_ERR_MEMORY;
            }
            if (!cvs_make_density(&st->mol, st->b_dens_in)) {
                free(ref0); cvs_release(st); return BM_ERR_MEMORY;
            }
            // Generate realistic Becke-like atom-centered spherical quadrature grid
            const uint32_t na = b->n_atoms;
            const float *atoms = st->mol.atoms;
            dispatch_apply(
                CVS_CPU_THREADS,
                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                ^(size_t tid) {
                    const uint32_t lo = (uint32_t)(((uint64_t)ng * tid) / CVS_CPU_THREADS);
                    const uint32_t hi = (uint32_t)(((uint64_t)ng * (tid + 1u)) / CVS_CPU_THREADS);
                    uint64_t rng = 0xD7138B01ull ^ (tid * 0x9E3779B97F4A7C15ull);
                    const double inv_ng = (double)na / (double)ng;
                    for (uint32_t g = lo; g < hi; g++) {
                        uint32_t a = g % na;
                        double u = cvs_u01(&rng);
                        double r = 0.08 + 2.8 * u * u;
                        double cz = 2.0 * cvs_u01(&rng) - 1.0;
                        double sz = sqrt(1.0 - cz * cz);
                        double ph = 2.0 * CVS_PI * cvs_u01(&rng);
                        st->b_grid[4u * g + 0u] = atoms[4u * a + 0u] + (float)(r * sz * cos(ph));
                        st->b_grid[4u * g + 1u] = atoms[4u * a + 1u] + (float)(r * sz * sin(ph));
                        st->b_grid[4u * g + 2u] = atoms[4u * a + 2u] + (float)(r * cz);
                        // Positive spherical shell quadrature weight
                        st->b_grid[4u * g + 3u] = (float)(4.0 * CVS_PI * r * r * 5.6 * u * inv_ng * 0.25);
                    }
                });
            memcpy(st->o_grid.contents, st->b_grid, (size_t)ng * 16u);
            memcpy(st->o_dens_in.contents, st->b_dens_in, mb);
            if (!cvs_ref_dft_pbe_f64(&st->mol, st->b_grid, ng, st->b_dens_in,
                                     1.0e-10, ref0, &ref_s0, &ref_s1)) {
                free(ref0); cvs_release(st); return BM_ERR_MEMORY;
            }
            st->has_mpsg = cvs_build_mpsg_dft(st);
        }

        // Verification block for both OURS and BASE (with --corrupt hook!)
        void (^verify_side)(int, int *, char *, size_t) =
            ^(int is_ours, int *pass_out, char *chk, size_t chk_sz) {
                const int do_corrupt =
                    (is_ours && request->corrupt == VS_OURS) ||
                    (!is_ours && request->corrupt == VS_BASE);
                if (kind == CVS_HETERO_ONE_ELECTRON) {
                    float *so = is_ours ? (float *)st->o_s_out.contents : st->b_s_out;
                    float *to = is_ours ? (float *)st->o_t_out.contents : st->b_t_out;
                    float *vo = is_ours ? (float *)st->o_v_out.contents : st->b_v_out;
                    if (do_corrupt) so[0] = NAN;
                    int p0 = 0, p1 = 0, p2 = 0;
                    double r0 = 0.0, r1 = 0.0, r2 = 0.0;
                    cvs_check_f32_strict(so, ref0, nn, 1.0e-4, &p0, &r0);
                    cvs_check_f32_strict(to, ref1, nn, 1.0e-4, &p1, &r1);
                    cvs_check_f32_strict(vo, ref2, nn, 1.0e-4, &p2, &r2);
                    *pass_out = p0 && p1 && p2;
                    snprintf(chk, chk_sz, "S=%.2e T=%.2e V=%.2e", r0, r1, r2);
                } else if (kind == CVS_HETERO_ERI_QUARTETS) {
                    float *eo = is_ours ? (float *)st->o_eri_out.contents : st->b_eri_out;
                    if (do_corrupt) eo[0] = NAN;
                    double r0 = 0.0;
                    cvs_check_f32_strict(eo, ref0, st->erip.n_quartets, 1.0e-4,
                                         pass_out, &r0);
                    snprintf(chk, chk_sz, "eri rel=%.2e", r0);
                } else if (kind == CVS_HETERO_FOCK_BUILD ||
                           kind == CVS_GPU_FOCK_BUILD) {
                    float *jo = is_ours ? (float *)st->o_j_out.contents : st->b_j_out;
                    float *ko = is_ours ? (float *)st->o_k_out.contents : st->b_k_out;
                    if (do_corrupt) jo[0] = NAN;
                    int p0 = 0, p1 = 0;
                    double r0 = 0.0, r1 = 0.0;
                    cvs_check_f32_strict(jo, ref0, nn, 1.0e-4, &p0, &r0);
                    cvs_check_f32_strict(ko, ref1, nn, 1.0e-4, &p1, &r1);
                    *pass_out = p0 && p1;
                    snprintf(chk, chk_sz, "J=%.2e K=%.2e", r0, r1);
                } else if (kind == CVS_GPU_RHF_SCF) {
                    float *po = is_ours ? (float *)st->o_p_out.contents : st->b_p_out;
                    float *fo = is_ours ? (float *)st->o_f_out.contents : st->b_f_out;
                    float *eno = is_ours ? (float *)st->o_en_out.contents : st->b_en_out;
                    if (do_corrupt) po[0] = NAN;
                    int p0 = 0, p1 = 0;
                    double r0 = 0.0, r1 = 0.0;
                    cvs_check_f32_strict(po, ref0, nn, 2.0e-3, &p0, &r0);
                    cvs_check_f32_strict(fo, ref1, nn, 2.0e-3, &p1, &r1);
                    double e_got = (double)eno[0];
                    double e_err = fabs(e_got - ref_s0);
                    double e_rel = e_err / (fabs(ref_s0) > 1.0 ? fabs(ref_s0) : 1.0);
                    int p2 = isfinite(e_got) && e_rel <= 5.0e-4;
                    *pass_out = p0 && p1 && p2;
                    snprintf(chk, chk_sz, "dE=%.2e P=%.2e F=%.2e", e_err, r0, r1);
                } else {
                    float *vo = is_ours ? (float *)st->o_vxc_out.contents : st->b_vxc_out;
                    float *exo = is_ours ? (float *)st->o_exc_out.contents : st->b_exc_out;
                    if (do_corrupt) vo[0] = NAN;
                    int p0 = 0;
                    double r0 = 0.0;
                    cvs_check_f32_strict(vo, ref0, nn, 5.0e-4, &p0, &r0);
                    double e_got = (double)exo[0], ne_got = (double)exo[1];
                    double er = fabs(e_got - ref_s0) / (fabs(ref_s0) > 1.0 ? fabs(ref_s0) : 1.0);
                    double nr = fabs(ne_got - ref_s1) / (fabs(ref_s1) > 1.0 ? fabs(ref_s1) : 1.0);
                    int p1 = isfinite(e_got) && isfinite(ne_got) &&
                             er <= 5.0e-4 && nr <= 5.0e-4;
                    *pass_out = p0 && p1;
                    snprintf(chk, chk_sz, "Vxc=%.2e Exc=%.2e Ne=%.2e", r0, er, nr);
                }
            };

        // Run OURS once and verify 100% of outputs
        ms = run_ours_once(st);
        if (ms != BM_OK) {
            free(ref0); free(ref1); free(ref2);
            snprintf(message, message_size, "ours execution failed (%d)", (int)ms);
            cvs_release(st);
            return ms;
        }
        verify_side(1, &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                    sizeof pair->check[VS_OURS]);

        // Enumerate, verify, and trial all Apple baseline candidates
        cvs_cand cands[CVS_MAX_CANDS];
        int ncands = 0;
        if (kind == CVS_HETERO_ONE_ELECTRON || kind == CVS_HETERO_FOCK_BUILD ||
            kind == CVS_GPU_FOCK_BUILD) {
            cands[ncands++] = CC_VFORCE_10C;
            cands[ncands++] = CC_GCD_10C;
        } else if (kind == CVS_HETERO_ERI_QUARTETS) {
            cands[ncands++] = CC_VFORCE_10C;
            cands[ncands++] = CC_GCD_10C;
            if (st->has_mpsg) {
                cands[ncands++] = CC_MPSG_L1;
                cands[ncands++] = CC_MPSG_L0;
                cands[ncands++] = CC_MPSG_EX_L1;
                cands[ncands++] = CC_MPSG_EX_L0;
            }
        } else if (kind == CVS_GPU_RHF_SCF) {
            cands[ncands++] = CC_LAPACK_10C;
            cands[ncands++] = CC_LAPACK_VFORCE_10C;
            cands[ncands++] = CC_MPS_LAPACK;
        } else {
            // CVS_HETERO_DFT_XC
            cands[ncands++] = CC_CBLAS_VFORCE_10C;
            cands[ncands++] = CC_CBLAS_GCD_10C;
            if (st->has_mpsg) {
                cands[ncands++] = CC_MPSG_L1;
                cands[ncands++] = CC_MPSG_L0;
                cands[ncands++] = CC_MPSG_EX_L1;
                cands[ncands++] = CC_MPSG_EX_L0;
            }
        }

        double best_shown = INFINITY;
        int best_idx = -1, best_pass = 0;
        char best_chk[160] = "no passing baseline";
        size_t tpos = 0u;
        pair->trials[0] = '\0';

        for (int ci = 0; ci < ncands; ci++) {
            cvs_cand c = cands[ci];
            const uint64_t vt0 = bm_cpu_now_ns();
            bm_status bs = run_base_cand(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - vt0;
            int c_pass = 0;
            char c_chk[160] = "failed";
            if (bs == BM_OK) {
                verify_side(0, &c_pass, c_chk, sizeof c_chk);
            }
            double med_ns = INFINITY;
            if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
                if (verify_ns >= 500000000ull) {
                    med_ns = (double)verify_ns;
                } else {
                    uint64_t w0 = bm_cpu_now_ns();
                    int w_runs = 0;
                    while (w_runs < 1 ||
                           (bm_cpu_now_ns() - w0 < CVS_TRIAL_WARM_NS &&
                            w_runs < 3)) {
                        if (run_base_cand(st, c) != BM_OK) break;
                        w_runs++;
                    }
                    double samples[CVS_TRIAL_SAMPLES];
                    int ok_s = 1;
                    for (int r = 0; r < CVS_TRIAL_SAMPLES; r++) {
                        uint64_t t0 = bm_cpu_now_ns();
                        if (run_base_cand(st, c) != BM_OK) { ok_s = 0; break; }
                        samples[r] = (double)(bm_cpu_now_ns() - t0);
                    }
                    if (ok_s) {
                        qsort(samples, CVS_TRIAL_SAMPLES, sizeof(double),
                              cvs_cmp_double);
                        med_ns = samples[CVS_TRIAL_SAMPLES / 2];
                    }
                }
            }
            const char *cname = cvs_cand_name(c);
            if (tpos + 1u < sizeof pair->trials) {
                const size_t rem_sz = sizeof pair->trials - tpos;
                int nwr = snprintf(pair->trials + tpos, rem_sz,
                                   "%s%s=%.4g", tpos > 0u ? " " : "", cname,
                                   isfinite(med_ns) ? med_ns : INFINITY);
                if (nwr > 0) {
                    tpos = ((size_t)nwr < rem_sz)
                               ? (tpos + (size_t)nwr)
                               : (sizeof pair->trials - 1u);
                }
            }
            double sh = isfinite(med_ns) ? cvs_shown_4g(med_ns) : INFINITY;
            if ((c_pass && (!best_pass || sh < best_shown)) || best_idx < 0) {
                best_shown = sh;
                best_idx = ci;
                best_pass = c_pass;
                snprintf(best_chk, sizeof best_chk, "%s", c_chk);
            }
            if (c == CC_MPSG_L1 && request->corrupt != VS_BASE &&
                verify_ns >= 1500000000ull && best_pass &&
                best_shown < (double)verify_ns * 0.05) {
                break;
            }
        }

        free(ref0); free(ref1); free(ref2);

        if (best_idx < 0) {
            snprintf(message, message_size, "no baseline candidate succeeded");
            cvs_release(st);
            return BM_ERR_UNSUPPORTED;
        }
        st->base_cand = cands[best_idx];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 cvs_cand_name(st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s",
                 best_chk);

        // Honest problem-minimum bytes & arithmetic FLOPs
        const double nd = (double)n, nad = (double)b->n_atoms,
                     nsd = (double)b->n_shells;
        if (kind == CVS_HETERO_ONE_ELECTRON) {
            pair->bytes = (double)(ab + sb * 2u + pb + 3u * mb);
            pair->flops = 0.5 * nsd * (nsd + 1.0) * 9.0 * (nad * 48.0 + 90.0);
        } else if (kind == CVS_HETERO_ERI_QUARTETS) {
            const double qd = (double)d0;
            pair->bytes = qd * 20.0 + (double)(sb * 2u + pb);
            pair->flops = qd * 81.0 * 64.0;
        } else if (kind == CVS_HETERO_FOCK_BUILD || kind == CVS_GPU_FOCK_BUILD) {
            pair->bytes = (double)(sb * 2u + pb + 3u * mb);
            // Effective screened pair work estimate
            pair->flops = 0.25 * nd * nd * nd * nd * 12.0;
        } else if (kind == CVS_GPU_RHF_SCF) {
            const double itd = (double)d1;
            pair->bytes = (double)(ab + sb * 2u + pb + 5u * mb);
            pair->flops = itd * (0.25 * nd * nd * nd * nd * 12.0 +
                                 16.0 * nd * nd * nd);
        } else {
            const double ngd = (double)d0;
            pair->bytes = ngd * 16.0 + (double)(sb * 2u + pb + 2u * mb);
            pair->flops = ngd * (4.0 * nd * nd + nsd * 42.0 + 220.0);
        }
        pair->calls = 1u;
        pair->state = st;
        pair->sample = cvs_sample;
        pair->release = cvs_release;
        return BM_OK;
    }
}
