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

#include <baremetal/mpm.h>
#include <baremetal/timing.h>

// Hidden CPU workers from src/cpu_mpm.c for BM_MPM_HETERO.
__attribute__((visibility("hidden"))) float
bm_mpm_sand_cdp(const bm_mpm_material *m);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_mpm_constitutive_range(const float *f, const float *pin, float *fo,
                              float *pout, float *tau,
                              const bm_mpm_material *mat, uint32_t threads,
                              uint32_t p0, uint32_t p1);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_mpm_p2g_zpart(uint32_t n, const float *x, const float *v,
                     const float *c, const float *tau, float *grid, float *halo,
                     const bm_mpm_p2g_params *p, uint32_t zs);
__attribute__((visibility("hidden"))) void
bm_cpu_mpm_halo_add(float *grid, const float *halo, const bm_mpm_grid *g,
                    uint32_t zs);
__attribute__((visibility("hidden"))) void
bm_cpu_mpm_zhist(uint32_t n, const float *x, const bm_mpm_grid *grid,
                 uint32_t stride, uint32_t *hist);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_mpm_grid_op_planes(const float *gin, float *gout,
                          const bm_mpm_grid_params *p, uint32_t threads,
                          uint32_t z0, uint32_t z1, float *max_speed);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_mpm_g2p_range(const float *grid, const float *x, const float *f,
                     const float *pin, float *xo, float *vo, float *co,
                     float *fo, float *pout, const bm_mpm_g2p_params *p,
                     uint32_t p0, uint32_t p1);

#define MPM_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define MPM_HETERO_SPLIT_CALLS 4u
#define MPM_HETERO_GPU_CALLS 4u
#define MPM_HETERO_CPU_CALLS 4u
#define MPM_HETERO_WINDOW_CALLS 128u
#define MPM_HETERO_WINDOW_MAX_CALLS 4096u
#define MPM_HETERO_WINDOW_NS 2e8
#define MPM_HETERO_RATE_WEIGHT 0.5
#define MPM_HETERO_SNAP_RATIO 1.15
#define MPM_HETERO_OH_CAP_NS 80000ull
#define MPM_HETERO_HYSTERESIS 0.02
#define MPM_HETERO_PLAN_MARGIN 0.97
#define MPM_HETERO_CPU_PROBE 1.25
#define MPM_HETERO_CPU_GUESS 8.0
#define MPM_HETERO_CPU_AGE 0.95
#define MPM_HETERO_MIN_FRAC 0.05
#define MPM_HETERO_MAX_FRAC 0.97
#define MPM_AUTO_GPU_MIN_WORK (1u << 15)
#define MPM_EW_TG 256u
#define MPM_SCAN_TG 1024u
#define MPM_BRICK_TG 128u
#define MPM_KCHUNK_PER_THREAD 2u
#define MPM_PART_ALIGN 32u
#define MPM_ZHIST_SAMPLES 65536u
#define MPM_SUM_BYTES ((size_t)BM_MPM_SUMMARY_WORDS * sizeof(uint32_t))

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_mpm_mode m)
{
    return m >= BM_MPM_AUTO && m <= BM_MPM_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range(id<MTLBuffer> buf, size_t off, size_t need)
{
    if (buf == nil || (off % 4u) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    return 1;
}

static inline int bufs_overlap(id<MTLBuffer> a, size_t a_off, size_t a_len,
                               id<MTLBuffer> b, size_t b_off, size_t b_len)
{
    if (a == nil || b == nil || a != b || a_len == 0u || b_len == 0u) return 0;
    return a_off < b_off + b_len && b_off < a_off + a_len;
}

static inline int check_tg_fit(id<MTLComputePipelineState> pso, uint32_t tg)
{
    return pso != nil && (uint32_t)pso.maxTotalThreadsPerThreadgroup >= tg;
}

// Threadgroup width: pref clamped to the pipeline limit, a multiple of 32.
static uint32_t tg_width(id<MTLComputePipelineState> pso, uint32_t pref)
{
    const uint32_t mx =
        pso != nil ? (uint32_t)pso.maxTotalThreadsPerThreadgroup : 0u;
    uint32_t w = mx < pref ? mx : pref;
    w &= ~31u;
    return w < 32u ? 32u : w;
}

static uint64_t gcd_u64(uint64_t a, uint64_t b)
{
    while (b != 0ull) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

// Rows per 128-byte cache line boundary for a row of stride_bytes.
static uint64_t cacheline_step_u64(uint64_t stride_bytes)
{
    const uint64_t g = gcd_u64(stride_bytes & 127ull, 128ull);
    return g > 0ull ? (128ull / g) : 128ull;
}

static inline uint64_t shape_key_mpm(uint32_t a, uint32_t b, uint32_t c,
                                     uint32_t d, uint32_t e, uint32_t f)
{
    uint64_t h = (uint64_t)a * 0x9E3779B97F4A7C15ull;
    h ^= (uint64_t)b * 0xBF58476D1CE4E5B9ull;
    h ^= (uint64_t)c * 0x94D049BB133111EBull;
    h ^= (uint64_t)d * 0xD6E8FEB86659FD93ull;
    h = (h ^ (h >> 29)) * 0xFF51AFD7ED558CCDull;
    h ^= (uint64_t)e * 0xC4CEB9FE1A85EC53ull;
    h ^= (uint64_t)f * 0x2545F4914F6CDD1Dull;
    h ^= h >> 33;
    return h == 0ull ? 1ull : h;
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static uint64_t f64_to_u64_nearest(double v)
{
    if (!isfinite(v) || v <= 0.0) return 0ull;
    return (uint64_t)(v + 0.5);
}

static inline uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

static inline uint64_t grid_nodes(const bm_mpm_grid *g)
{
    return (uint64_t)g->nx * g->ny * g->nz;
}

static inline int plastic_needed(bm_mpm_model m)
{
    return m == BM_MPM_SNOW || m == BM_MPM_SAND;
}

// ---------------------------------------------------------------------------
// Host / MSL layout-matched parameter structs
// ---------------------------------------------------------------------------

typedef struct mpm_gp {
    uint32_t n, nx, ny, nz;
    uint32_t zlo, zhi, mode, model;
    uint32_t has_pin, has_pout, has_order, kchunk;
    uint32_t nbx, nby, nbz, nbricks;
    uint32_t pad, wall, ncoll, items;
    float dx, inv_dx, dt, mass;
    float coef, c4, mu, la;
    float lo, hi, hard, cdp;
    float bulk, gamma, damp, wmu;
    float gx, gy, gz, spare;
} mpm_gp;

typedef struct mpm_coll_p {
    uint32_t kind, bc, r0, r1;
    float cx, cy, cz, r;
    float hx, hy, hz, mu;
    float nx, ny, nz, r2;
    float vx, vy, vz, r3;
} mpm_coll_p;

_Static_assert(sizeof(mpm_gp) == 160u, "mpm_gp layout");
_Static_assert(sizeof(mpm_coll_p) == 80u, "mpm_coll_p layout");

static void gp_geo(mpm_gp *g, const bm_mpm_grid *grid)
{
    g->nx = grid->nx;
    g->ny = grid->ny;
    g->nz = grid->nz;
    g->dx = grid->dx;
    g->inv_dx = 1.0f / grid->dx;
    g->c4 = 4.0f * g->inv_dx * g->inv_dx;
    g->nbx = div_up(grid->nx - 2u, BM_MPM_BRICK);
    g->nby = div_up(grid->ny - 2u, BM_MPM_BRICK);
    g->nbz = div_up(grid->nz - 2u, BM_MPM_BRICK);
    g->nbricks = g->nbx * g->nby * g->nbz;
}

static void gp_mat(mpm_gp *g, const bm_mpm_material *m)
{
    g->model = (uint32_t)m->model;
    g->mu = m->mu;
    g->la = m->lambda;
    g->lo = 1.0f - m->theta_c;
    g->hi = 1.0f + m->theta_s;
    g->hard = m->hardening;
    g->cdp = bm_mpm_sand_cdp(m);
    g->bulk = m->bulk;
    g->gamma = m->gamma;
}

static void gp_grid_op(mpm_gp *g, mpm_coll_p *cl, const bm_mpm_grid_params *p)
{
    gp_geo(g, &p->grid);
    g->dt = p->dt;
    g->gx = p->gravity[0];
    g->gy = p->gravity[1];
    g->gz = p->gravity[2];
    g->damp = expf(-p->damping * p->dt);
    g->pad = p->pad;
    g->wall = (uint32_t)p->wall;
    g->wmu = p->wall_friction;
    g->ncoll = p->n_colliders;
    memset(cl, 0, BM_MPM_MAX_COLLIDERS * sizeof(mpm_coll_p));
    for (uint32_t i = 0u; i < p->n_colliders; i++) {
        const bm_mpm_collider *s = &p->colliders[i];
        mpm_coll_p *c = &cl[i];
        c->kind = (uint32_t)s->kind;
        c->bc = (uint32_t)s->boundary;
        c->r = s->radius;
        c->mu = s->friction;
        c->cx = s->center[0];
        c->cy = s->center[1];
        c->cz = s->center[2];
        c->hx = s->half[0];
        c->hy = s->half[1];
        c->hz = s->half[2];
        c->vx = s->velocity[0];
        c->vy = s->velocity[1];
        c->vz = s->velocity[2];
        const float l = sqrtf(s->normal[0] * s->normal[0] +
                              s->normal[1] * s->normal[1] +
                              s->normal[2] * s->normal[2]);
        c->nx = l > 0.0f ? s->normal[0] / l : 0.0f;
        c->ny = l > 0.0f ? s->normal[1] / l : 0.0f;
        c->nz = l > 0.0f ? s->normal[2] / l : 0.0f;
    }
}

// Upper bound of one particle's largest grid contribution; when n of them
// stay below FLT_MAX / 4 no accumulated node can overflow.
static int p2g_bounded(uint32_t n, float mass, float coef, float dx,
                       int has_tau)
{
    const double cap = BM_MPM_MAX_ABS;
    const double a = (double)mass * cap +
                     (has_tau ? fabs((double)coef) * cap : 0.0);
    const double per =
        (double)mass * cap + a * 3.0 * 2.0 * (double)dx + (double)mass;
    return per * (double)n < (double)FLT_MAX / 4.0;
}

// ---------------------------------------------------------------------------
// Metal shaders
// ---------------------------------------------------------------------------

static NSString *mpm_metal_source(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "#define MPM_NONFINITE 1u\n"
        "#define MPM_RANGE 2u\n"
        "#define MPM_MAX_ABS 1.0e6f\n"
        "#define MPM_FMAX 3.40282347e+38f\n"
        "#define MPM_SWEEPS 4\n"
        "#define MPM_HARDEN_CAP 10.0f\n"
        "#define MPM_SAND_MIN_SV 1.0e-6f\n"
        "#define MPM_FLUID_MIN_J 1.0e-6f\n"
        "#define MPM_TILE_NODES 216u\n"
        "#define MPM_NO_BRICK 0xFFFFFFFFu\n"
        "\n"
        "struct mpm_gp {\n"
        "    uint n, nx, ny, nz;\n"
        "    uint zlo, zhi, mode, model;\n"
        "    uint has_pin, has_pout, has_order, kchunk;\n"
        "    uint nbx, nby, nbz, nbricks;\n"
        "    uint pad, wall, ncoll, items;\n"
        "    float dx, inv_dx, dt, mass;\n"
        "    float coef, c4, mu, la;\n"
        "    float lo, hi, hard, cdp;\n"
        "    float bulk, gamma, damp, wmu;\n"
        "    float gx, gy, gz, spare;\n"
        "};\n"
        "\n"
        "struct mpm_coll {\n"
        "    uint kind, bc, r0, r1;\n"
        "    float cx, cy, cz, r;\n"
        "    float hx, hy, hz, mu;\n"
        "    float nx, ny, nz, r2;\n"
        "    float vx, vy, vz, r3;\n"
        "};\n"
        "\n"
        "static inline uint val_flags(float x)\n"
        "{\n"
        "    const float a = fabs(x);\n"
        "    if (!(a <= MPM_FMAX)) return MPM_NONFINITE;\n"
        "    return a <= MPM_MAX_ABS ? 0u : MPM_RANGE;\n"
        "}\n"
        "\n"
        "static inline uint fin_flag(float x) { return isfinite(x) ? 0u : MPM_NONFINITE; }\n"
        "\n"
        "static inline void report(device atomic_uint *acc, uint f)\n"
        "{\n"
        "    if (f == 0u) return;\n"
        "    atomic_fetch_or_explicit(&acc[0], f, memory_order_relaxed);\n"
        "    if ((f & MPM_NONFINITE) != 0u) {\n"
        "        atomic_fetch_add_explicit(&acc[1], 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Polar SVD (mirrors the CPU one) ----\n"
        "\n"
        "static inline void jac_rot(thread float &spp, thread float &sqq,\n"
        "                           thread float &spq, thread float &spr,\n"
        "                           thread float &sqr, thread float &a0,\n"
        "                           thread float &b0, thread float &a1,\n"
        "                           thread float &b1, thread float &a2,\n"
        "                           thread float &b2)\n"
        "{\n"
        "    const float apq = spq;\n"
        "    const bool nz = apq != 0.0f;\n"
        "    const float den = nz ? apq + apq : 1.0f;\n"
        "    const float th = (sqq - spp) / den;\n"
        "    float t = 1.0f / (fabs(th) + sqrt(fma(th, th, 1.0f)));\n"
        "    t = th < 0.0f ? -t : t;\n"
        "    t = nz ? t : 0.0f;\n"
        "    const float c = 1.0f / sqrt(fma(t, t, 1.0f));\n"
        "    const float s = t * c;\n"
        "    spp = fma(-t, apq, spp);\n"
        "    sqq = fma(t, apq, sqq);\n"
        "    spq = 0.0f;\n"
        "    const float pr = spr, qr = sqr;\n"
        "    spr = fma(-s, qr, c * pr);\n"
        "    sqr = fma(c, qr, s * pr);\n"
        "    float x = a0, y = b0;\n"
        "    a0 = fma(-s, y, c * x);\n"
        "    b0 = fma(c, y, s * x);\n"
        "    x = a1;\n"
        "    y = b1;\n"
        "    a1 = fma(-s, y, c * x);\n"
        "    b1 = fma(c, y, s * x);\n"
        "    x = a2;\n"
        "    y = b2;\n"
        "    a2 = fma(-s, y, c * x);\n"
        "    b2 = fma(c, y, s * x);\n"
        "}\n"
        "\n"
        "static inline void col_swap(bool m, thread float *x, thread float *y, int i,\n"
        "                            int j)\n"
        "{\n"
        "    for (int r = 0; r < 3; r++) {\n"
        "        const float xi = x[r * 3 + i], xj = x[r * 3 + j];\n"
        "        x[r * 3 + i] = m ? xj : xi;\n"
        "        x[r * 3 + j] = m ? -xi : xj;\n"
        "        const float yi = y[r * 3 + i], yj = y[r * 3 + j];\n"
        "        y[r * 3 + i] = m ? yj : yi;\n"
        "        y[r * 3 + j] = m ? -yi : yj;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline void qr_step(thread float *b, thread float *u, int i, int j)\n"
        "{\n"
        "    const float ga = b[i * 3 + i], gb = b[j * 3 + i];\n"
        "    const float r2 = fma(gb, gb, ga * ga);\n"
        "    const bool pos = r2 > 0.0f;\n"
        "    const float r = pos ? sqrt(r2) : 1.0f;\n"
        "    const float c = pos ? ga / r : 1.0f;\n"
        "    const float s = pos ? gb / r : 0.0f;\n"
        "    for (int k = 0; k < 3; k++) {\n"
        "        const float x = b[i * 3 + k], y = b[j * 3 + k];\n"
        "        b[i * 3 + k] = fma(s, y, c * x);\n"
        "        b[j * 3 + k] = fma(-s, x, c * y);\n"
        "        const float p = u[k * 3 + i], q = u[k * 3 + j];\n"
        "        u[k * 3 + i] = fma(s, q, c * p);\n"
        "        u[k * 3 + j] = fma(-s, p, c * q);\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline void svd3(const thread float *a, thread float *u,\n"
        "                        thread float *sig, thread float *v)\n"
        "{\n"
        "    float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s11 = 0.0f, s12 = 0.0f,\n"
        "          s22 = 0.0f;\n"
        "    for (int k = 0; k < 3; k++) {\n"
        "        const float x = a[k * 3 + 0], y = a[k * 3 + 1], z = a[k * 3 + 2];\n"
        "        s00 = fma(x, x, s00);\n"
        "        s01 = fma(x, y, s01);\n"
        "        s02 = fma(x, z, s02);\n"
        "        s11 = fma(y, y, s11);\n"
        "        s12 = fma(y, z, s12);\n"
        "        s22 = fma(z, z, s22);\n"
        "    }\n"
        "    float v00 = 1.0f, v01 = 0.0f, v02 = 0.0f, v10 = 0.0f, v11 = 1.0f,\n"
        "          v12 = 0.0f, v20 = 0.0f, v21 = 0.0f, v22 = 1.0f;\n"
        "    for (int sw = 0; sw < MPM_SWEEPS; sw++) {\n"
        "        jac_rot(s00, s11, s01, s02, s12, v00, v01, v10, v11, v20, v21);\n"
        "        jac_rot(s00, s22, s02, s01, s12, v00, v02, v10, v12, v20, v22);\n"
        "        jac_rot(s11, s22, s12, s01, s02, v01, v02, v11, v12, v21, v22);\n"
        "    }\n"
        "    v[0] = v00;\n"
        "    v[1] = v01;\n"
        "    v[2] = v02;\n"
        "    v[3] = v10;\n"
        "    v[4] = v11;\n"
        "    v[5] = v12;\n"
        "    v[6] = v20;\n"
        "    v[7] = v21;\n"
        "    v[8] = v22;\n"
        "    float b[9];\n"
        "    for (int r = 0; r < 3; r++) {\n"
        "        for (int c = 0; c < 3; c++) {\n"
        "            const float acc = a[r * 3 + 0] * v[0 * 3 + c];\n"
        "            b[r * 3 + c] = fma(a[r * 3 + 2], v[2 * 3 + c],\n"
        "                               fma(a[r * 3 + 1], v[1 * 3 + c], acc));\n"
        "        }\n"
        "    }\n"
        "    float n0 = fma(b[6], b[6], fma(b[3], b[3], b[0] * b[0]));\n"
        "    float n1 = fma(b[7], b[7], fma(b[4], b[4], b[1] * b[1]));\n"
        "    float n2 = fma(b[8], b[8], fma(b[5], b[5], b[2] * b[2]));\n"
        "    bool m = n0 < n1;\n"
        "    col_swap(m, b, v, 0, 1);\n"
        "    float t = n0;\n"
        "    n0 = m ? n1 : n0;\n"
        "    n1 = m ? t : n1;\n"
        "    m = n0 < n2;\n"
        "    col_swap(m, b, v, 0, 2);\n"
        "    t = n0;\n"
        "    n0 = m ? n2 : n0;\n"
        "    n2 = m ? t : n2;\n"
        "    m = n1 < n2;\n"
        "    col_swap(m, b, v, 1, 2);\n"
        "    for (int k = 0; k < 9; k++) u[k] = (k % 4 == 0) ? 1.0f : 0.0f;\n"
        "    qr_step(b, u, 0, 1);\n"
        "    qr_step(b, u, 0, 2);\n"
        "    qr_step(b, u, 1, 2);\n"
        "    sig[0] = b[0];\n"
        "    sig[1] = b[4];\n"
        "    sig[2] = b[8];\n"
        "}\n"
        "\n"
        "// ---- Constitutive models ----\n"
        "\n"
        "static inline float det3(const thread float *f)\n"
        "{\n"
        "    const float c0 = fma(-f[5], f[7], f[4] * f[8]);\n"
        "    const float c1 = fma(-f[5], f[6], f[3] * f[8]);\n"
        "    const float c2 = fma(-f[4], f[6], f[3] * f[7]);\n"
        "    return fma(f[2], c2, fma(-f[1], c1, f[0] * c0));\n"
        "}\n"
        "\n"
        "// out = U diag(d) W^T\n"
        "static inline void udw(const thread float *u, const thread float *d,\n"
        "                       const thread float *w, thread float *out)\n"
        "{\n"
        "    for (int r = 0; r < 3; r++) {\n"
        "        for (int c = 0; c < 3; c++) {\n"
        "            const float acc = (u[r * 3 + 0] * d[0]) * w[c * 3 + 0];\n"
        "            out[r * 3 + c] =\n"
        "                fma(u[r * 3 + 2] * d[2], w[c * 3 + 2],\n"
        "                    fma(u[r * 3 + 1] * d[1], w[c * 3 + 1], acc));\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "static void model_eval(constant mpm_gp &p, const thread float *f, float pl,\n"
        "                       thread float *fo, thread float &plo, thread float *tau)\n"
        "{\n"
        "    if (p.model == 3u) {\n"
        "        const float j = max(det3(f), MPM_FLUID_MIN_J);\n"
        "        const float pr = (pow(j, -p.gamma) - 1.0f) * p.bulk;\n"
        "        const float d = -(j * pr);\n"
        "        const float cr = pow(j, 1.0f / 3.0f);\n"
        "        for (int k = 0; k < 9; k++) {\n"
        "            tau[k] = (k % 4 == 0) ? d : 0.0f;\n"
        "            fo[k] = (k % 4 == 0) ? cr : 0.0f;\n"
        "        }\n"
        "        plo = j;\n"
        "        return;\n"
        "    }\n"
        "    float u[9], s[3], w[9], d[3];\n"
        "    svd3(f, u, s, w);\n"
        "    const float mu2 = 2.0f * p.mu;\n"
        "    if (p.model == 0u) {\n"
        "        const float j = (s[0] * s[1]) * s[2];\n"
        "        const float vol = ((j - 1.0f) * j) * p.la;\n"
        "        for (int k = 0; k < 3; k++) d[k] = fma(mu2, s[k] * s[k] - s[k], vol);\n"
        "        for (int k = 0; k < 9; k++) fo[k] = f[k];\n"
        "        plo = pl;\n"
        "    } else if (p.model == 1u) {\n"
        "        float sc[3];\n"
        "        for (int k = 0; k < 3; k++) sc[k] = min(max(s[k], p.lo), p.hi);\n"
        "        const float jo = (s[0] * s[1]) * s[2];\n"
        "        const float jn = (sc[0] * sc[1]) * sc[2];\n"
        "        const float jp = pl * (jo / jn);\n"
        "        const float e = min(max((1.0f - jp) * p.hard, -MPM_HARDEN_CAP),\n"
        "                            MPM_HARDEN_CAP);\n"
        "        const float h = exp(e);\n"
        "        const float mu2h = mu2 * h;\n"
        "        const float vol = (h * p.la) * ((jn - 1.0f) * jn);\n"
        "        for (int k = 0; k < 3; k++) {\n"
        "            d[k] = fma(mu2h, sc[k] * sc[k] - sc[k], vol);\n"
        "        }\n"
        "        udw(u, sc, w, fo);\n"
        "        plo = jp;\n"
        "    } else {\n"
        "        float e[3], hh[3], en[3], ex[3];\n"
        "        for (int k = 0; k < 3; k++) e[k] = log(max(s[k], MPM_SAND_MIN_SV));\n"
        "        const float tr = (e[0] + e[1]) + e[2];\n"
        "        const float mean = tr * (1.0f / 3.0f);\n"
        "        for (int k = 0; k < 3; k++) hh[k] = e[k] - mean;\n"
        "        const float nrm =\n"
        "            sqrt(fma(hh[2], hh[2], fma(hh[1], hh[1], hh[0] * hh[0])));\n"
        "        const float enrm =\n"
        "            sqrt(fma(e[2], e[2], fma(e[1], e[1], e[0] * e[0])));\n"
        "        const float dg = fma(tr, p.cdp, nrm);\n"
        "        const bool tip = tr >= 0.0f;\n"
        "        const bool proj = !tip && dg > 0.0f;\n"
        "        const float safe = proj ? nrm : 1.0f;\n"
        "        const float scl = proj ? dg / safe : 0.0f;\n"
        "        for (int k = 0; k < 3; k++) {\n"
        "            en[k] = tip ? 0.0f : fma(-scl, hh[k], e[k]);\n"
        "            ex[k] = exp(en[k]);\n"
        "        }\n"
        "        const float dq = tip ? enrm : (proj ? dg : 0.0f);\n"
        "        const float vol = ((en[0] + en[1]) + en[2]) * p.la;\n"
        "        for (int k = 0; k < 3; k++) d[k] = fma(mu2, en[k], vol);\n"
        "        udw(u, ex, w, fo);\n"
        "        plo = pl + dq;\n"
        "    }\n"
        "    udw(u, d, u, tau);\n"
        "}\n"
        "\n"
        "// ---- Transfer helpers ----\n"
        "\n"
        "static inline uint stencil(float3 xp, constant mpm_gp &p, thread uint3 &b,\n"
        "                           thread float3 &fx)\n"
        "{\n"
        "    uint f = 0u;\n"
        "    for (int a = 0; a < 3; a++) {\n"
        "        const float xa = xp[a];\n"
        "        if (!isfinite(xa)) return MPM_NONFINITE;\n"
        "        const float t = fma(xa, p.inv_dx, -0.5f);\n"
        "        const uint na = a == 0 ? p.nx : (a == 1 ? p.ny : p.nz);\n"
        "        if (!(t >= 0.0f && t < float(na - 2u))) {\n"
        "            f |= MPM_RANGE;\n"
        "            continue;\n"
        "        }\n"
        "        const float bf = floor(t);\n"
        "        b[a] = uint(bf);\n"
        "        fx[a] = fma(xa, p.inv_dx, -bf);\n"
        "    }\n"
        "    return f;\n"
        "}\n"
        "\n"
        "static inline void weights(float fx, thread float *w, thread float *d,\n"
        "                           float dx)\n"
        "{\n"
        "    const float a = 1.5f - fx, b = fx - 1.0f, c = fx - 0.5f;\n"
        "    w[0] = 0.5f * a * a;\n"
        "    w[1] = 0.75f - b * b;\n"
        "    w[2] = 0.5f * c * c;\n"
        "    d[0] = (0.0f - fx) * dx;\n"
        "    d[1] = (1.0f - fx) * dx;\n"
        "    d[2] = (2.0f - fx) * dx;\n"
        "}\n"
        "\n"
        "static inline float3 load3(device const float *a, uint i)\n"
        "{\n"
        "    return float3(a[i * 3u], a[i * 3u + 1u], a[i * 3u + 2u]);\n"
        "}\n"
        "\n"
        "static inline void tg_add(threadgroup atomic_uint *a, float v)\n"
        "{\n"
        "    uint old = atomic_load_explicit(a, memory_order_relaxed);\n"
        "    while (!atomic_compare_exchange_weak_explicit(\n"
        "        a, &old, as_type<uint>(as_type<float>(old) + v),\n"
        "        memory_order_relaxed, memory_order_relaxed)) {\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Kernels ----\n"
        "\n"
        "kernel void mpm_zero_u32(device uint *b [[buffer(0)]],\n"
        "                         constant uint &cnt [[buffer(1)]],\n"
        "                         uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    const uint i = gid * 4u;\n"
        "    if (i >= cnt) return;\n"
        "    if (cnt - i >= 4u) {\n"
        "        ((device packed_uint4 *)b)[gid] = packed_uint4(0u);\n"
        "        return;\n"
        "    }\n"
        "    for (uint k = i; k < cnt; k++) b[k] = 0u;\n"
        "}\n"
        "\n"
        "kernel void mpm_constitutive(device const float *f [[buffer(0)]],\n"
        "                             device const float *pin [[buffer(1)]],\n"
        "                             device float *fo [[buffer(2)]],\n"
        "                             device float *pout [[buffer(3)]],\n"
        "                             device float *tau [[buffer(4)]],\n"
        "                             device atomic_uint *acc [[buffer(5)]],\n"
        "                             constant mpm_gp &p [[buffer(6)]],\n"
        "                             uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid >= p.n) return;\n"
        "    float fl[9], fol[9], tl[9];\n"
        "    uint flags = 0u;\n"
        "    for (int k = 0; k < 9; k++) {\n"
        "        fl[k] = f[gid * 9u + k];\n"
        "        flags |= val_flags(fl[k]);\n"
        "    }\n"
        "    float pl = 1.0f;\n"
        "    if (p.has_pin != 0u) {\n"
        "        pl = pin[gid];\n"
        "        flags |= val_flags(pl);\n"
        "    }\n"
        "    if (flags != 0u) {\n"
        "        report(acc, flags);\n"
        "        return;\n"
        "    }\n"
        "    float plo;\n"
        "    model_eval(p, fl, pl, fol, plo, tl);\n"
        "    uint nf = fin_flag(plo);\n"
        "    for (int k = 0; k < 9; k++) {\n"
        "        nf |= fin_flag(fol[k]) | fin_flag(tl[k]);\n"
        "        fo[gid * 9u + k] = fol[k];\n"
        "        tau[gid * 9u + k] = tl[k];\n"
        "    }\n"
        "    if (p.has_pout != 0u) pout[gid] = plo;\n"
        "    report(acc, nf);\n"
        "}\n"
        "\n"
        "// Bins particles with base z in [zlo, zhi) into bricks of 4^3 base cells and\n"
        "// flags every particle outside the stencil domain.\n"
        "kernel void mpm_count(device const float *x [[buffer(0)]],\n"
        "                      device uint2 *br [[buffer(1)]],\n"
        "                      device atomic_uint *cnt [[buffer(2)]],\n"
        "                      device atomic_uint *acc [[buffer(3)]],\n"
        "                      constant mpm_gp &p [[buffer(4)]],\n"
        "                      uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid >= p.n) return;\n"
        "    uint3 b = uint3(0u);\n"
        "    float3 fx = float3(0.0f);\n"
        "    const uint f = stencil(load3(x, gid), p, b, fx);\n"
        "    uint2 r = uint2(MPM_NO_BRICK, 0u);\n"
        "    if (f == 0u && b.z >= p.zlo && b.z < p.zhi) {\n"
        "        const uint bid = ((b.z >> 2) * p.nby + (b.y >> 2)) * p.nbx + (b.x >> 2);\n"
        "        r = uint2(bid, atomic_fetch_add_explicit(&cnt[bid], 1u,\n"
        "                                                 memory_order_relaxed));\n"
        "    }\n"
        "    br[gid] = r;\n"
        "    report(acc, f);\n"
        "}\n"
        "\n"
        "// One threadgroup: brick offsets, work-item offsets (kchunk particles per\n"
        "// item), and the indirect dispatch arguments, in offs[0 .. 2 nb + 5).\n"
        "kernel void mpm_scan(device const uint *cnt [[buffer(0)]],\n"
        "                     device uint *offs [[buffer(1)]],\n"
        "                     constant mpm_gp &p [[buffer(2)]],\n"
        "                     uint tid [[thread_index_in_threadgroup]],\n"
        "                     uint tgs [[threads_per_threadgroup]],\n"
        "                     uint sl [[thread_index_in_simdgroup]],\n"
        "                     uint sg [[simdgroup_index_in_threadgroup]],\n"
        "                     uint nsg [[simdgroups_per_threadgroup]])\n"
        "{\n"
        "    threadgroup uint sa[32], sb[32], xa[32], xb[32];\n"
        "    const uint nb = p.nbricks, K = p.kchunk;\n"
        "    const uint per = (nb + tgs - 1u) / tgs;\n"
        "    const uint b0 = min(tid * per, nb), b1 = min(b0 + per, nb);\n"
        "    uint a = 0u, w = 0u;\n"
        "    for (uint b = b0; b < b1; b++) {\n"
        "        const uint c = cnt[b];\n"
        "        a += c;\n"
        "        w += (c + K - 1u) / K;\n"
        "    }\n"
        "    const uint ea = simd_prefix_exclusive_sum(a);\n"
        "    const uint ew = simd_prefix_exclusive_sum(w);\n"
        "    const uint ta = simd_sum(a), tw = simd_sum(w);\n"
        "    if (sl == 0u) {\n"
        "        sa[sg] = ta;\n"
        "        sb[sg] = tw;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        const uint va = sl < nsg ? sa[sl] : 0u;\n"
        "        const uint vw = sl < nsg ? sb[sl] : 0u;\n"
        "        xa[sl] = simd_prefix_exclusive_sum(va);\n"
        "        xb[sl] = simd_prefix_exclusive_sum(vw);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    a = ea + xa[sg];\n"
        "    w = ew + xb[sg];\n"
        "    for (uint b = b0; b < b1; b++) {\n"
        "        const uint c = cnt[b];\n"
        "        offs[b] = a;\n"
        "        offs[nb + 1u + b] = w;\n"
        "        a += c;\n"
        "        w += (c + K - 1u) / K;\n"
        "    }\n"
        "    if (tid == tgs - 1u) {\n"
        "        offs[nb] = a;\n"
        "        offs[2u * nb + 1u] = w;\n"
        "        offs[2u * nb + 2u] = max(w, 1u);\n"
        "        offs[2u * nb + 3u] = 1u;\n"
        "        offs[2u * nb + 4u] = 1u;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void mpm_scatter(device const uint2 *br [[buffer(0)]],\n"
        "                        device const uint *offs [[buffer(1)]],\n"
        "                        device uint *sidx [[buffer(2)]],\n"
        "                        constant mpm_gp &p [[buffer(3)]],\n"
        "                        uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid >= p.n) return;\n"
        "    const uint2 r = br[gid];\n"
        "    if (r.x != MPM_NO_BRICK) sidx[offs[r.x] + r.y] = gid;\n"
        "}\n"
        "\n"
        "// One threadgroup per work item (up to kchunk particles of one brick): the\n"
        "// particles scatter into a 6^3-node threadgroup tile, which then flushes to\n"
        "// the grid with one device atomic per touched node component. mode 0: no\n"
        "// stress; 1: tau array; 2: fused return mapping and stress, writing F and\n"
        "// the plastic state back in place.\n"
        "kernel void mpm_p2g_brick(device const float *x [[buffer(0)]],\n"
        "                          device const float *v [[buffer(1)]],\n"
        "                          device const float *c [[buffer(2)]],\n"
        "                          device const float *tau [[buffer(3)]],\n"
        "                          device float *f [[buffer(4)]],\n"
        "                          device float *pl [[buffer(5)]],\n"
        "                          device const uint *sidx [[buffer(6)]],\n"
        "                          device const uint *offs [[buffer(7)]],\n"
        "                          device atomic_float *grid [[buffer(8)]],\n"
        "                          device atomic_uint *acc [[buffer(9)]],\n"
        "                          constant mpm_gp &p [[buffer(10)]],\n"
        "                          uint item [[threadgroup_position_in_grid]],\n"
        "                          uint tid [[thread_index_in_threadgroup]],\n"
        "                          uint tgs [[threads_per_threadgroup]])\n"
        "{\n"
        "    threadgroup atomic_uint tile[MPM_TILE_NODES * 4u];\n"
        "    const uint nb = p.nbricks;\n"
        "    device const uint *woff = offs + nb + 1u;\n"
        "    if (item >= woff[nb]) return;\n"
        "    uint lo = 0u, hi = nb;\n"
        "    while (hi - lo > 1u) {\n"
        "        const uint mid = (lo + hi) >> 1;\n"
        "        if (woff[mid] <= item) {\n"
        "            lo = mid;\n"
        "        } else {\n"
        "            hi = mid;\n"
        "        }\n"
        "    }\n"
        "    const uint bk = lo;\n"
        "    const uint pbeg = offs[bk] + (item - woff[bk]) * p.kchunk;\n"
        "    const uint pend = min(pbeg + p.kchunk, offs[bk + 1u]);\n"
        "    const uint plane_b = p.nbx * p.nby;\n"
        "    const uint bz = bk / plane_b, rem = bk - bz * plane_b;\n"
        "    const uint by = rem / p.nbx, bx = rem - by * p.nbx;\n"
        "    const uint ox = bx * 4u, oy = by * 4u, oz = bz * 4u;\n"
        "    for (uint i = tid; i < MPM_TILE_NODES * 4u; i += tgs) {\n"
        "        atomic_store_explicit(&tile[i], 0u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint flags = 0u;\n"
        "    const float m = p.mass;\n"
        "    for (uint q = pbeg + tid; q < pend; q += tgs) {\n"
        "        const uint pi = sidx[q];\n"
        "        uint3 b = uint3(0u);\n"
        "        float3 fx = float3(0.0f);\n"
        "        stencil(load3(x, pi), p, b, fx);\n"
        "        uint fq = 0u;\n"
        "        float vp[3], cp[9], tl[9];\n"
        "        for (int k = 0; k < 3; k++) {\n"
        "            vp[k] = v[pi * 3u + k];\n"
        "            fq |= val_flags(vp[k]);\n"
        "        }\n"
        "        for (int k = 0; k < 9; k++) {\n"
        "            cp[k] = c[pi * 9u + k];\n"
        "            fq |= val_flags(cp[k]);\n"
        "            tl[k] = 0.0f;\n"
        "        }\n"
        "        if (p.mode == 1u) {\n"
        "            for (int k = 0; k < 9; k++) {\n"
        "                tl[k] = tau[pi * 9u + k];\n"
        "                fq |= val_flags(tl[k]);\n"
        "            }\n"
        "        } else if (p.mode == 2u) {\n"
        "            float fl[9], fol[9];\n"
        "            for (int k = 0; k < 9; k++) {\n"
        "                fl[k] = f[pi * 9u + k];\n"
        "                fq |= val_flags(fl[k]);\n"
        "            }\n"
        "            float pv = 1.0f;\n"
        "            if (p.has_pin != 0u) {\n"
        "                pv = pl[pi];\n"
        "                fq |= val_flags(pv);\n"
        "            }\n"
        "            if (fq == 0u) {\n"
        "                float plo;\n"
        "                model_eval(p, fl, pv, fol, plo, tl);\n"
        "                fq |= fin_flag(plo);\n"
        "                for (int k = 0; k < 9; k++) {\n"
        "                    fq |= fin_flag(fol[k]) | fin_flag(tl[k]);\n"
        "                }\n"
        "                if (p.model != 0u) {\n"
        "                    for (int k = 0; k < 9; k++) f[pi * 9u + k] = fol[k];\n"
        "                }\n"
        "                if (p.has_pout != 0u) pl[pi] = plo;\n"
        "            }\n"
        "        }\n"
        "        flags |= fq;\n"
        "        if (fq != 0u) continue;\n"
        "        const float4 a0 = float4(fma(p.coef, tl[0], m * cp[0]),\n"
        "                                 fma(p.coef, tl[3], m * cp[3]),\n"
        "                                 fma(p.coef, tl[6], m * cp[6]), 0.0f);\n"
        "        const float4 a1 = float4(fma(p.coef, tl[1], m * cp[1]),\n"
        "                                 fma(p.coef, tl[4], m * cp[4]),\n"
        "                                 fma(p.coef, tl[7], m * cp[7]), 0.0f);\n"
        "        const float4 a2 = float4(fma(p.coef, tl[2], m * cp[2]),\n"
        "                                 fma(p.coef, tl[5], m * cp[5]),\n"
        "                                 fma(p.coef, tl[8], m * cp[8]), 0.0f);\n"
        "        const float4 base = float4(m * vp[0], m * vp[1], m * vp[2], m);\n"
        "        float wx[3], wy[3], wz[3], dxs[3], dys[3], dzs[3];\n"
        "        weights(fx.x, wx, dxs, p.dx);\n"
        "        weights(fx.y, wy, dys, p.dx);\n"
        "        weights(fx.z, wz, dzs, p.dx);\n"
        "        const uint lx = b.x - ox, ly = b.y - oy, lz = b.z - oz;\n"
        "        for (uint k = 0u; k < 3u; k++) {\n"
        "            const float4 tk = fma(a2, float4(dzs[k]), base);\n"
        "            for (uint jj = 0u; jj < 3u; jj++) {\n"
        "                const float4 tj = fma(a1, float4(dys[jj]), tk);\n"
        "                const float wjk = wy[jj] * wz[k];\n"
        "                const uint row = ((lz + k) * 6u + (ly + jj)) * 6u + lx;\n"
        "                for (uint i = 0u; i < 3u; i++) {\n"
        "                    const float4 ct =\n"
        "                        fma(a0, float4(dxs[i]), tj) * (wx[i] * wjk);\n"
        "                    threadgroup atomic_uint *t = &tile[(row + i) * 4u];\n"
        "                    tg_add(t + 0, ct.x);\n"
        "                    tg_add(t + 1, ct.y);\n"
        "                    tg_add(t + 2, ct.z);\n"
        "                    tg_add(t + 3, ct.w);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint i = tid; i < MPM_TILE_NODES; i += tgs) {\n"
        "        const uint mb = atomic_load_explicit(&tile[i * 4u + 3u],\n"
        "                                             memory_order_relaxed);\n"
        "        if (mb == 0u) continue;\n"
        "        const uint lz = i / 36u, ly = (i / 6u) % 6u, lx = i % 6u;\n"
        "        const uint gx = ox + lx, gy = oy + ly, gz = oz + lz;\n"
        "        if (gx >= p.nx || gy >= p.ny || gz >= p.nz) continue;\n"
        "        const uint node = (gz * p.ny + gy) * p.nx + gx;\n"
        "        device atomic_float *g = grid + node * 4u;\n"
        "        for (uint k = 0u; k < 3u; k++) {\n"
        "            const float val = as_type<float>(atomic_load_explicit(\n"
        "                &tile[i * 4u + k], memory_order_relaxed));\n"
        "            if (val != 0.0f) {\n"
        "                atomic_fetch_add_explicit(g + k, val, memory_order_relaxed);\n"
        "            }\n"
        "        }\n"
        "        atomic_fetch_add_explicit(g + 3, as_type<float>(mb),\n"
        "                                  memory_order_relaxed);\n"
        "    }\n"
        "    report(acc, flags);\n"
        "}\n"
        "\n"
        "// Non-finite scan of grid planes [zlo, zhi).\n"
        "kernel void mpm_finite(device const float *grid [[buffer(0)]],\n"
        "                       device atomic_uint *acc [[buffer(1)]],\n"
        "                       constant mpm_gp &p [[buffer(2)]],\n"
        "                       uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    const uint plane = p.nx * p.ny;\n"
        "    if (gid >= (p.zhi - p.zlo) * plane) return;\n"
        "    const float4 g = ((device const packed_float4 *)grid)[p.zlo * plane + gid];\n"
        "    report(acc, fin_flag(g.x) | fin_flag(g.y) | fin_flag(g.z) | fin_flag(g.w));\n"
        "}\n"
        "\n"
        "static inline float3 apply_bc(float3 v, float3 nrm, uint bc, float mu)\n"
        "{\n"
        "    if (bc == 0u) return float3(0.0f);\n"
        "    const float vn = v.x * nrm.x + v.y * nrm.y + v.z * nrm.z;\n"
        "    if (!(vn < 0.0f)) return v;\n"
        "    const float3 t = v - vn * nrm;\n"
        "    if (bc == 1u) return t;\n"
        "    const float lt = sqrt(t.x * t.x + t.y * t.y + t.z * t.z);\n"
        "    if (lt + mu * vn <= 0.0f) return float3(0.0f);\n"
        "    return t * (1.0f + mu * vn / lt);\n"
        "}\n"
        "\n"
        "static inline bool coll_inside(constant mpm_coll &c, float3 xg,\n"
        "                               thread float3 &nrm)\n"
        "{\n"
        "    const float3 d = xg - float3(c.cx, c.cy, c.cz);\n"
        "    if (c.kind == 0u) {\n"
        "        const float l = sqrt(d.x * d.x + d.y * d.y + d.z * d.z);\n"
        "        if (!(l < c.r)) return false;\n"
        "        nrm = l > 0.0f ? d / l : float3(0.0f, 0.0f, 1.0f);\n"
        "        return true;\n"
        "    }\n"
        "    if (c.kind == 1u) {\n"
        "        const float3 q = fabs(d) - float3(c.hx, c.hy, c.hz);\n"
        "        if (!(q.x < 0.0f) || !(q.y < 0.0f) || !(q.z < 0.0f)) return false;\n"
        "        uint ax = 0u;\n"
        "        float qa = q.x;\n"
        "        if (q.y > qa) {\n"
        "            ax = 1u;\n"
        "            qa = q.y;\n"
        "        }\n"
        "        if (q.z > qa) ax = 2u;\n"
        "        nrm = float3(0.0f);\n"
        "        nrm[ax] = d[ax] < 0.0f ? -1.0f : 1.0f;\n"
        "        return true;\n"
        "    }\n"
        "    const float phi = d.x * c.nx + d.y * c.ny + d.z * c.nz;\n"
        "    if (!(phi < 0.0f)) return false;\n"
        "    nrm = float3(c.nx, c.ny, c.nz);\n"
        "    return true;\n"
        "}\n"
        "\n"
        "// Grid update of planes [zlo, zhi); gin may equal gout.\n"
        "kernel void mpm_grid_op(device const float *gin [[buffer(0)]],\n"
        "                        device float *gout [[buffer(1)]],\n"
        "                        constant mpm_coll *cl [[buffer(2)]],\n"
        "                        device atomic_uint *acc [[buffer(3)]],\n"
        "                        constant mpm_gp &p [[buffer(4)]],\n"
        "                        uint gid [[thread_position_in_grid]],\n"
        "                        uint sl [[thread_index_in_simdgroup]])\n"
        "{\n"
        "    const uint plane = p.nx * p.ny;\n"
        "    float speed = 0.0f;\n"
        "    uint flags = 0u;\n"
        "    if (gid < (p.zhi - p.zlo) * plane) {\n"
        "        const uint node = p.zlo * plane + gid;\n"
        "        const float4 g = ((device const packed_float4 *)gin)[node];\n"
        "        float4 out = float4(0.0f);\n"
        "        if (!isfinite(g.x) || !isfinite(g.y) || !isfinite(g.z) ||\n"
        "            !isfinite(g.w)) {\n"
        "            flags = MPM_NONFINITE;\n"
        "        } else {\n"
        "            if (g.w < 0.0f) flags = MPM_RANGE;\n"
        "            if (g.w > 0.0f) {\n"
        "                const float m = g.w;\n"
        "                float3 v = float3((g.x / m + p.dt * p.gx) * p.damp,\n"
        "                                  (g.y / m + p.dt * p.gy) * p.damp,\n"
        "                                  (g.z / m + p.dt * p.gz) * p.damp);\n"
        "                const uint k = node / plane, rr = node - k * plane;\n"
        "                const uint jj = rr / p.nx, i = rr - jj * p.nx;\n"
        "                const uint idx[3] = {i, jj, k};\n"
        "                const uint nn[3] = {p.nx, p.ny, p.nz};\n"
        "                for (int a = 0; a < 3; a++) {\n"
        "                    float3 nrm = float3(0.0f);\n"
        "                    if (idx[a] < p.pad) {\n"
        "                        nrm[a] = 1.0f;\n"
        "                        v = apply_bc(v, nrm, p.wall, p.wmu);\n"
        "                    }\n"
        "                    if (idx[a] >= nn[a] - p.pad) {\n"
        "                        nrm[a] = -1.0f;\n"
        "                        v = apply_bc(v, nrm, p.wall, p.wmu);\n"
        "                    }\n"
        "                }\n"
        "                if (p.ncoll > 0u) {\n"
        "                    const float3 xg =\n"
        "                        float3(float(i) * p.dx, float(jj) * p.dx,\n"
        "                               float(k) * p.dx);\n"
        "                    for (uint ci = 0u; ci < p.ncoll; ci++) {\n"
        "                        float3 nrm;\n"
        "                        if (!coll_inside(cl[ci], xg, nrm)) continue;\n"
        "                        const float3 cv = float3(cl[ci].vx, cl[ci].vy, cl[ci].vz);\n"
        "                        v = apply_bc(v - cv, nrm, cl[ci].bc, cl[ci].mu) + cv;\n"
        "                    }\n"
        "                }\n"
        "                const float am = max(fabs(v.x), max(fabs(v.y), fabs(v.z)));\n"
        "                if (!isfinite(am)) {\n"
        "                    flags |= MPM_NONFINITE;\n"
        "                } else if (am > 1.0e18f) {\n"
        "                    const float3 r = v / am;\n"
        "                    const float sp = am * sqrt(r.x * r.x + r.y * r.y + r.z * r.z);\n"
        "                    if (!isfinite(sp)) {\n"
        "                        flags |= MPM_NONFINITE;\n"
        "                    } else {\n"
        "                        speed = sp;\n"
        "                    }\n"
        "                } else if (am > 0.0f) {\n"
        "                    speed = sqrt(v.x * v.x + v.y * v.y + v.z * v.z);\n"
        "                }\n"
        "                out = float4(v, m);\n"
        "            }\n"
        "        }\n"
        "        ((device packed_float4 *)gout)[node] = packed_float4(out);\n"
        "    }\n"
        "    const float mx = simd_max(speed);\n"
        "    if (sl == 0u && mx > 0.0f) {\n"
        "        atomic_fetch_max_explicit(&acc[2], as_type<uint>(mx),\n"
        "                                  memory_order_relaxed);\n"
        "    }\n"
        "    report(acc, flags);\n"
        "}\n"
        "\n"
        "// G2P of particles [0, n), or of the binned order sidx[0 .. offs[nb]) when\n"
        "// has_order is set. mode 1 applies the return mapping to F'.\n"
        "kernel void mpm_g2p(device const float *grid [[buffer(0)]],\n"
        "                    device const float *x [[buffer(1)]],\n"
        "                    device const float *f [[buffer(2)]],\n"
        "                    device const float *pin [[buffer(3)]],\n"
        "                    device float *xo [[buffer(4)]],\n"
        "                    device float *vo [[buffer(5)]],\n"
        "                    device float *co [[buffer(6)]],\n"
        "                    device float *fo [[buffer(7)]],\n"
        "                    device float *pout [[buffer(8)]],\n"
        "                    device const uint *sidx [[buffer(9)]],\n"
        "                    device const uint *offs [[buffer(10)]],\n"
        "                    device atomic_uint *acc [[buffer(11)]],\n"
        "                    constant mpm_gp &p [[buffer(12)]],\n"
        "                    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    uint pi = gid;\n"
        "    if (p.has_order != 0u) {\n"
        "        if (gid >= offs[p.nbricks]) return;\n"
        "        pi = sidx[gid];\n"
        "    } else if (gid >= p.n) {\n"
        "        return;\n"
        "    }\n"
        "    const float3 xp = load3(x, pi);\n"
        "    float fp[9];\n"
        "    uint3 b = uint3(0u);\n"
        "    float3 fx = float3(0.0f);\n"
        "    uint flags = stencil(xp, p, b, fx);\n"
        "    for (int k = 0; k < 9; k++) {\n"
        "        fp[k] = f[pi * 9u + k];\n"
        "        flags |= val_flags(fp[k]);\n"
        "    }\n"
        "    if (flags != 0u) {\n"
        "        report(acc, flags);\n"
        "        return;\n"
        "    }\n"
        "    float wx[3], wy[3], wz[3], dxs[3], dys[3], dzs[3];\n"
        "    weights(fx.x, wx, dxs, p.dx);\n"
        "    weights(fx.y, wy, dys, p.dx);\n"
        "    weights(fx.z, wz, dzs, p.dx);\n"
        "    device const packed_float4 *g4 = (device const packed_float4 *)grid;\n"
        "    float4 vacc = float4(0.0f), b0 = vacc, b1 = vacc, b2 = vacc;\n"
        "    for (uint k = 0u; k < 3u; k++) {\n"
        "        for (uint jj = 0u; jj < 3u; jj++) {\n"
        "            const uint row = ((b.z + k) * p.ny + (b.y + jj)) * p.nx + b.x;\n"
        "            const float wjk = wy[jj] * wz[k];\n"
        "            for (uint i = 0u; i < 3u; i++) {\n"
        "                const float4 wg = float4(g4[row + i]) * (wx[i] * wjk);\n"
        "                vacc += wg;\n"
        "                b0 = fma(wg, float4(dxs[i]), b0);\n"
        "                b1 = fma(wg, float4(dys[jj]), b1);\n"
        "                b2 = fma(wg, float4(dzs[k]), b2);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    b0 *= p.c4;\n"
        "    b1 *= p.c4;\n"
        "    b2 *= p.c4;\n"
        "    float cc[9], ff[9];\n"
        "    for (int r = 0; r < 3; r++) {\n"
        "        cc[r * 3 + 0] = b0[r];\n"
        "        cc[r * 3 + 1] = b1[r];\n"
        "        cc[r * 3 + 2] = b2[r];\n"
        "    }\n"
        "    for (int r = 0; r < 3; r++) {\n"
        "        for (int cI = 0; cI < 3; cI++) {\n"
        "            float a = fp[r * 3 + cI];\n"
        "            for (int k = 0; k < 3; k++) {\n"
        "                a = fma(p.dt * cc[r * 3 + k], fp[k * 3 + cI], a);\n"
        "            }\n"
        "            ff[r * 3 + cI] = a;\n"
        "        }\n"
        "    }\n"
        "    float xx[3];\n"
        "    const uint nn[3] = {p.nx, p.ny, p.nz};\n"
        "    for (int a = 0; a < 3; a++) {\n"
        "        const float xn = fma(p.dt, vacc[a], xp[a]);\n"
        "        const float lo = float(p.pad) * p.dx;\n"
        "        const float hi = float(nn[a] - 1u - p.pad) * p.dx;\n"
        "        xx[a] = min(max(xn, lo), hi);\n"
        "        flags |= fin_flag(xn) | fin_flag(vacc[a]);\n"
        "    }\n"
        "    for (int k = 0; k < 9; k++) flags |= fin_flag(cc[k]) | fin_flag(ff[k]);\n"
        "    if (flags != 0u) {\n"
        "        report(acc, flags);\n"
        "        return;\n"
        "    }\n"
        "    if (p.mode != 0u) {\n"
        "        uint pf = 0u;\n"
        "        for (int k = 0; k < 9; k++) pf |= val_flags(ff[k]);\n"
        "        float pv = 1.0f;\n"
        "        if (p.has_pin != 0u) {\n"
        "            pv = pin[pi];\n"
        "            pf |= val_flags(pv);\n"
        "        }\n"
        "        if (pf != 0u) {\n"
        "            report(acc, pf);\n"
        "            return;\n"
        "        }\n"
        "        float fol[9], tl[9], plo;\n"
        "        model_eval(p, ff, pv, fol, plo, tl);\n"
        "        pf = fin_flag(plo);\n"
        "        for (int k = 0; k < 9; k++) {\n"
        "            pf |= fin_flag(fol[k]);\n"
        "            ff[k] = fol[k];\n"
        "        }\n"
        "        if (p.has_pout != 0u) pout[pi] = plo;\n"
        "        flags |= pf;\n"
        "    }\n"
        "    for (int k = 0; k < 3; k++) {\n"
        "        vo[pi * 3u + k] = vacc[k];\n"
        "        xo[pi * 3u + k] = xx[k];\n"
        "    }\n"
        "    for (int k = 0; k < 9; k++) {\n"
        "        co[pi * 9u + k] = cc[k];\n"
        "        fo[pi * 9u + k] = ff[k];\n"
        "    }\n"
        "    report(acc, flags);\n"
        "}\n"
        "\n"
        "kernel void mpm_finalize(device const uint *acc [[buffer(0)]],\n"
        "                         device uint *sum [[buffer(1)]],\n"
        "                         device const uint *offs [[buffer(2)]],\n"
        "                         constant mpm_gp &p [[buffer(3)]])\n"
        "{\n"
        "    const uint f = acc[0];\n"
        "    sum[0] = p.has_order != 0u ? offs[p.nbricks] : p.items;\n"
        "    sum[1] = acc[1];\n"
        "    sum[2] = acc[2];\n"
        "    sum[3] = (f & MPM_NONFINITE) != 0u ? 1u : ((f & MPM_RANGE) != 0u ? 2u : 0u);\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Per-device shader and pipeline cache
// ---------------------------------------------------------------------------

enum {
    P_ZERO, P_CONS, P_COUNT, P_SCAN, P_SCATTER, P_BRICK, P_FINITE, P_GRID,
    P_G2P, P_FIN, P_NUM
};

static const char *const g_mpm_pso_names[P_NUM] = {
    "mpm_zero_u32", "mpm_constitutive", "mpm_count",   "mpm_scan",
    "mpm_scatter",  "mpm_p2g_brick",    "mpm_finite",  "mpm_grid_op",
    "mpm_g2p",      "mpm_finalize"};

typedef struct mpm_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLBuffer> ro_dummy;
    id<MTLComputePipelineState> pso[P_NUM];
    struct mpm_gpu_cache *next;
} mpm_gpu_cache;

static pthread_mutex_t g_mpm_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static mpm_gpu_cache *g_mpm_cache_head = NULL;

static void clear_mpm_cache(mpm_gpu_cache *n)
{
    n->dev = nil;
    n->lib = nil;
    n->ro_dummy = nil;
    for (int i = 0; i < P_NUM; i++) n->pso[i] = nil;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib,
                                            const char *name, char *msg,
                                            size_t msz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:@(name)];
    if (fn == nil) {
        if (msg != NULL && msz > 0u && msg[0] == '\0') {
            snprintf(msg, msz, "missing Metal kernel %s", name);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg != NULL && msz > 0u && msg[0] == '\0') {
        snprintf(msg, msz, "PSO build failed for %s: %s", name,
                 err != nil ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static mpm_gpu_cache *get_mpm_gpu_cache(id<MTLDevice> dev, char *msg,
                                        size_t msz)
{
    pthread_mutex_lock(&g_mpm_cache_lock);
    for (mpm_gpu_cache *c = g_mpm_cache_head; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_mpm_cache_lock);
            return c;
        }
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:mpm_metal_source()
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (msg != NULL && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String
                                : "unknown");
        }
        pthread_mutex_unlock(&g_mpm_cache_lock);
        return NULL;
    }
    mpm_gpu_cache *n = (mpm_gpu_cache *)calloc(1u, sizeof(mpm_gpu_cache));
    if (n == NULL) {
        set_msg(msg, msz, "out of memory allocating mpm GPU cache");
        pthread_mutex_unlock(&g_mpm_cache_lock);
        return NULL;
    }
    n->dev = dev;
    n->lib = lib;
    n->ro_dummy = [dev newBufferWithLength:256u
                                   options:MTLResourceStorageModeShared];
    if (n->ro_dummy != nil) {
        memset(n->ro_dummy.contents, 0, 256u);
    } else {
        set_msg(msg, msz, "failed to allocate mpm dummy buffer");
    }
    int ok = n->ro_dummy != nil;
    for (int i = 0; i < P_NUM && ok; i++) {
        n->pso[i] = make_pso(dev, lib, g_mpm_pso_names[i], msg, msz);
        ok = n->pso[i] != nil;
    }
    if (!ok) {
        clear_mpm_cache(n);
        free(n);
        pthread_mutex_unlock(&g_mpm_cache_lock);
        return NULL;
    }
    n->next = g_mpm_cache_head;
    g_mpm_cache_head = n;
    pthread_mutex_unlock(&g_mpm_cache_lock);
    return n;
}

// ---------------------------------------------------------------------------
// Per-slot MTLSharedEvent scratch pool (no completion handlers)
// ---------------------------------------------------------------------------

enum {
    SC_ACC = 0,  // flags, non-finite count, max-speed bits
    SC_CNT = 1,  // particles per brick
    SC_OFF = 2,  // brick offsets, work-item offsets, indirect arguments
    SC_BR = 3,   // (brick, rank) per particle
    SC_SIDX = 4, // binned particle order
    SC_SINK = 5, // private writable sink for absent outputs
    SC_PRIV_COUNT = 6
};

enum { SC_SH_STAT = 0, SC_SH_COUNT = 1 };

@interface BmMpmScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SC_PRIV_COUNT];
    id<MTLBuffer> _sh[SC_SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmMpmScratch
- (void)dealloc
{
    for (int i = 0; i < SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < SC_SH_COUNT; i++) _sh[i] = nil;
}
@end

static int ensure_priv(BmMpmScratch *sc, id<MTLDevice> dev, int slot,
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

static int ensure_sh(BmMpmScratch *sc, id<MTLDevice> dev, int slot,
                     size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_sh[slot] == nil || sc->_sh[slot].length < need) {
        sc->_sh[slot] =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModeShared];
    }
    return sc->_sh[slot] != nil;
}

static int sc_prepare(BmMpmScratch *sc, id<MTLDevice> dev, const size_t *need)
{
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        if (need[i] > 0u && !ensure_priv(sc, dev, i, need[i])) return 0;
    }
    return 1;
}

@interface BmMpmScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmMpmScratch *> *_slots;
}
- (BmMpmScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmMpmScratch *)sc;
@end

@implementation BmMpmScratchPool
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
- (BmMpmScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmMpmScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmMpmScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmMpmScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmMpmScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Engine lifecycle and the shape-keyed adaptive split
// ---------------------------------------------------------------------------

enum { OP_CONS = 0, OP_P2G = 1, OP_GRID = 2, OP_G2P = 3, OP_COUNT = 4 };
enum { PLAN_SPLIT = 0, PLAN_GPU = 1, PLAN_CPU = 2, PLAN_COUNT = 3 };

typedef struct mpm_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double wall[PLAN_COUNT];
    double cpu_alone_ns;
    uint32_t plan;
    uint32_t window_plan;
    uint32_t ph;
    uint32_t span;
} mpm_hetero_state;

struct bm_gpu_mpm {
    bm_mpm_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    mpm_gpu_cache *cache;
    BmMpmScratch *sync_scratch;
    BmMpmScratchPool *encode_pool;
    void *host_scratch;
    size_t host_scratch_cap;
    float user_split_frac;
    mpm_hetero_state hetero[OP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_mpm_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static mpm_gpu_cache *lazy_cache_build(bm_gpu_mpm *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    mpm_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_mpm_build_lock);
    if (c->cache == NULL) {
        mpm_gpu_cache *built = get_mpm_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    mpm_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_mpm_build_lock);
    return out;
}

static mpm_gpu_cache *lazy_cache_get(const bm_gpu_mpm *ctx_in)
{
    return lazy_cache_build((bm_gpu_mpm *)ctx_in, NULL, 0u);
}

static int ensure_host(bm_gpu_mpm *ctx, size_t bytes)
{
    if (bytes <= ctx->host_scratch_cap) return 1;
    void *p = realloc(ctx->host_scratch, bytes);
    if (p == NULL) return 0;
    ctx->host_scratch = p;
    ctx->host_scratch_cap = bytes;
    return 1;
}

static bm_status wait_event_spin(bm_gpu_mpm *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + MPM_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_mpm *eng,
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

static bm_status summary_status(uint32_t code)
{
    if (code == 1u) return BM_ERR_NONFINITE;
    if (code == 2u) return BM_ERR_RANGE;
    return BM_OK;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * MPM_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = MPM_HETERO_RATE_WEIGHT * cur +
                (1.0 - MPM_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > MPM_HETERO_OH_CAP_NS) ns = MPM_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

// Plain average: a minimum-biased one would favor the plan with the noisier
// call time, and the split's CPU share is the noisy one.
static void update_wall(double *slot, uint64_t ns)
{
    *slot = *slot <= 0.0 ? (double)ns : 0.25 * (double)ns + 0.75 * (*slot);
}

// The split only pays when the CPU share does not cost the GPU more memory
// bandwidth than it saves, and on a small shape the GPU's fixed cost per
// call can exceed the whole CPU run. In every window of calls the first 4
// run the split (the first of them refreshes the rates), the next 4 run the
// GPU alone, the next 4 the CPU alone when it looks within reach of the
// faster of the other two, and the rest use whichever plan has the lowest
// call time. The CPU alone competes only in a window that timed it, so a
// stale time never picks it. A window starts at MPM_HETERO_WINDOW_CALLS
// calls and doubles, while its calls fit in MPM_HETERO_WINDOW_NS, each time
// it ends on the plan the one before it ended on, so a settled shape spends
// ever less of its time on plans that lose.
//
// The CPU alone looks within reach when its last time alone, or the time its
// rate predicts, is within MPM_HETERO_CPU_PROBE of the best plan. That last
// time shrinks by MPM_HETERO_CPU_AGE in every window that does not run the
// CPU alone, so one slow run under load does not rule it out for good. The
// split's CPU share runs slower per item than the CPU alone (fewer threads,
// the GPU working beside it), so on a small shape its rate can understate
// the CPU alone several times over; until the CPU alone has a time of its
// own, the prediction only has to come within MPM_HETERO_CPU_GUESS.
static int hetero_cpu_worth_probing(const mpm_hetero_state *tr, double work)
{
    if (tr->plan == PLAN_CPU) return 1;
    const double a = tr->wall[PLAN_SPLIT], b = tr->wall[PLAN_GPU];
    const double best = (b > 0.0 && (a <= 0.0 || b < a)) ? b : a;
    if (best <= 0.0) return 0;
    if (tr->cpu_alone_ns > 0.0 &&
        tr->cpu_alone_ns <= MPM_HETERO_CPU_PROBE * best) {
        return 1;
    }
    if (tr->cpu_rate <= 0.0) return 0;
    const double bound = tr->cpu_alone_ns > 0.0 ? MPM_HETERO_CPU_PROBE
                                                : MPM_HETERO_CPU_GUESS;
    return work / tr->cpu_rate <= bound * best;
}

static int hetero_plan_for_call(const bm_gpu_mpm *eng, int op, uint64_t key,
                                double work)
{
    if (eng->user_split_frac > 0.0f) return PLAN_SPLIT;
    const mpm_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return PLAN_SPLIT;
    const uint32_t ph = tr->ph;
    const uint32_t gpu_end = MPM_HETERO_SPLIT_CALLS + MPM_HETERO_GPU_CALLS;
    if (ph < MPM_HETERO_SPLIT_CALLS) return PLAN_SPLIT;
    if (ph < gpu_end) return PLAN_GPU;
    if (ph < gpu_end + MPM_HETERO_CPU_CALLS &&
        hetero_cpu_worth_probing(tr, work)) {
        return PLAN_CPU;
    }
    return (int)tr->plan;
}

// Until the current plan has a time, any timed plan replaces it.
static void hetero_pick_plan(mpm_hetero_state *tr)
{
    uint32_t best = tr->plan;
    if (tr->wall[best] <= 0.0) {
        for (uint32_t k = 0u; k < PLAN_COUNT; k++) {
            if (tr->wall[k] > 0.0 &&
                (tr->wall[best] <= 0.0 || tr->wall[k] < tr->wall[best])) {
                best = k;
            }
        }
        if (tr->wall[best] <= 0.0) return;
    }
    for (uint32_t k = 0u; k < PLAN_COUNT; k++) {
        if (tr->wall[k] > 0.0 &&
            tr->wall[k] < MPM_HETERO_PLAN_MARGIN * tr->wall[best]) {
            best = k;
        }
    }
    tr->plan = best;
}

static void hetero_next_call(mpm_hetero_state *tr)
{
    tr->calls++;
    tr->ph++;
    tr->recal = 0u;
    const uint32_t span =
        tr->span != 0u ? tr->span : MPM_HETERO_WINDOW_CALLS;
    if (tr->ph < span) return;
    const double t = tr->wall[tr->plan];
    if (tr->plan != tr->window_plan) {
        tr->span = MPM_HETERO_WINDOW_CALLS;
    } else if (span < MPM_HETERO_WINDOW_MAX_CALLS && t > 0.0 &&
               2.0 * (double)span * t <= MPM_HETERO_WINDOW_NS) {
        tr->span = 2u * span;
    }
    tr->window_plan = tr->plan;
    tr->ph = 0u;
    tr->recal = 1u;
    if (tr->plan != PLAN_CPU) {
        tr->wall[PLAN_CPU] = 0.0;
        tr->cpu_alone_ns *= MPM_HETERO_CPU_AGE;
    }
}

static void hetero_record_plan(bm_gpu_mpm *eng, int op, uint64_t key,
                               int plan, uint64_t wall_ns)
{
    mpm_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    // A probe's first half also pays for leaving the plan before it (waking
    // threads, raising clocks, moving cache lines), so only its second half
    // is timed.
    const uint32_t ph = tr->ph;
    const uint32_t start = MPM_HETERO_SPLIT_CALLS +
                           (plan == PLAN_CPU ? MPM_HETERO_GPU_CALLS : 0u);
    const uint32_t settle = (plan == PLAN_CPU ? MPM_HETERO_CPU_CALLS
                                              : MPM_HETERO_GPU_CALLS) / 2u;
    if (ph < start || ph >= start + settle) {
        update_wall(&tr->wall[plan], wall_ns);
        if (plan == PLAN_CPU) tr->cpu_alone_ns = (double)wall_ns;
        hetero_pick_plan(tr);
    }
    hetero_next_call(tr);
}

static int want_hetero_cal_wait(bm_gpu_mpm *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    mpm_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls == 0u || tr->recal != 0u) ? 1 : 0;
}

static double hetero_choose_frac(bm_gpu_mpm *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    mpm_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = init_frac;
        return init_frac;
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        const double num = total_work / tr->cpu_rate - tr->gpu_launch_ns;
        const double den =
            total_work * (1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate);
        double f = (den > 0.0) ? (num / den) : init_frac;
        if (f <= 0.0) {
            if (tr->recal != 0u) {
                tr->gpu_frac = MPM_HETERO_MIN_FRAC;
                return MPM_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < MPM_HETERO_MIN_FRAC) f = MPM_HETERO_MIN_FRAC;
        if (f > MPM_HETERO_MAX_FRAC) f = MPM_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= MPM_HETERO_HYSTERESIS) {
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
        if (d > 0.0 && d < (double)MPM_HETERO_OH_CAP_NS) return (uint64_t)d;
    }
    return 20000ull;
}

// A calibration call waits for the GPU timestamps, which takes longer than
// the spin an ordinary call ends with, so its wall time would make the split
// look slower than it is; record_wall is 0 for it unless every call of this
// caller waits the same way.
static void hetero_record(bm_gpu_mpm *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns,
                          int used_wait_ts, int record_wall, uint64_t wall_ns)
{
    if (eng->user_split_frac > 0.0f) return;
    mpm_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    // Every split call times its CPU share; only the GPU's rate needs the
    // timestamps of a calibration call.
    update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
    if (used_wait_ts && gpu_ns > 0ull) {
        update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
    }
    if (record_wall) {
        update_wall(&tr->wall[PLAN_SPLIT], wall_ns);
        hetero_pick_plan(tr);
    }
    hetero_next_call(tr);
}

static uint32_t compute_aligned_gpu_count(uint32_t total, uint64_t align,
                                          double frac)
{
    if (align == 0ull) align = 1ull;
    if ((uint64_t)total < 2ull * align) return 0u;
    const uint64_t max_gpu = (((uint64_t)total - 1ull) / align) * align;
    uint64_t g = f64_to_u64_nearest((double)total * frac);
    g = ((g + align / 2ull) / align) * align;
    if (g < align) g = align;
    if (g > max_gpu) g = max_gpu;
    return (uint32_t)g;
}

// P2G split: GPU base planes [0, zs), CPU [zs, nzb). The GPU writes grid
// planes [0, zs + 2), so zs + 2 must fall on a 128-byte line boundary.
static uint32_t p2g_split_planes(const uint32_t *pre, uint32_t nzb,
                                 uint64_t step, double frac)
{
    const double total = (double)pre[nzb];
    if (total <= 0.0) return 0u;
    const double target = frac * total;
    uint32_t best = 0u;
    double best_d = 0.0;
    for (uint32_t zs = 1u; zs < nzb; zs++) {
        if (((uint64_t)zs + 2ull) % step != 0ull) continue;
        const double d = fabs((double)pre[zs] - target);
        if (best == 0u || d < best_d) {
            best = zs;
            best_d = d;
        }
    }
    return best;
}

static bm_mpm_mode resolve_mode(bm_gpu_mpm *eng, int any_priv, uint64_t work)
{
    if (eng->mode == BM_MPM_CPU) return BM_MPM_CPU;
    if (eng->mode == BM_MPM_GPU) return BM_MPM_GPU;
    if (eng->mode == BM_MPM_HETERO) return BM_MPM_HETERO;
    // BM_MPM_AUTO: private buffers run on the GPU at every shape.
    if (any_priv) return BM_MPM_GPU;
    if (work < MPM_AUTO_GPU_MIN_WORK) return BM_MPM_CPU;
    return BM_MPM_GPU;
}

bm_status bm_gpu_mpm_create(void *device, void *queue, bm_mpm_mode mode,
                            bm_gpu_mpm **out, char *message,
                            size_t message_size)
{
    if (message != NULL && message_size > 0u) message[0] = '\0';
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gpu_mpm_create arguments");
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
        BmMpmScratch *sync_sc = [[BmMpmScratch alloc] init];
        BmMpmScratchPool *pool = [[BmMpmScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal shared event or scratch pool");
            return BM_ERR_METAL;
        }
        bm_gpu_mpm *eng = (bm_gpu_mpm *)calloc(1u, sizeof(bm_gpu_mpm));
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
    if (mode != BM_MPM_CPU && mode != BM_MPM_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_mpm_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_mpm_free(bm_gpu_mpm *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        free(ctx->host_scratch);
        ctx->host_scratch = NULL;
        ctx->host_scratch_cap = 0u;
        ctx->sync_scratch = nil;
        ctx->encode_pool = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_mpm_set_split(bm_gpu_mpm *ctx, float gpu_frac)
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
// Encoding. Every op checks pipeline limits before it opens its one compute
// encoder; the encoder's dispatches run in order.
// ---------------------------------------------------------------------------

static void need_base(size_t *need)
{
    memset(need, 0, SC_PRIV_COUNT * sizeof(size_t));
    need[SC_ACC] = 16u;
    need[SC_SINK] = 64u;
}

static void need_p2g(size_t *need, uint32_t n, const bm_mpm_grid *g)
{
    mpm_gp gp;
    memset(&gp, 0, sizeof gp);
    gp_geo(&gp, g);
    need[SC_CNT] = (size_t)gp.nbricks * 4u;
    need[SC_OFF] = ((size_t)gp.nbricks * 2u + 5u) * 4u;
    need[SC_BR] = (size_t)n * 8u;
    need[SC_SIDX] = (size_t)n * 4u;
}

static int fits(mpm_gpu_cache *c, int idx, uint32_t pref)
{
    return check_tg_fit(c->pso[idx], tg_width(c->pso[idx], pref));
}

static int base_fits(mpm_gpu_cache *c)
{
    return fits(c, P_ZERO, MPM_EW_TG) && check_tg_fit(c->pso[P_FIN], 1u);
}

static int p2g_fits(mpm_gpu_cache *c)
{
    return fits(c, P_COUNT, MPM_EW_TG) && fits(c, P_SCAN, MPM_SCAN_TG) &&
           fits(c, P_SCATTER, MPM_EW_TG) && fits(c, P_BRICK, MPM_BRICK_TG) &&
           fits(c, P_FINITE, MPM_EW_TG);
}

static void enc_1d(id<MTLComputeCommandEncoder> enc,
                   id<MTLComputePipelineState> pso, uint32_t count)
{
    const uint32_t w = tg_width(pso, MPM_EW_TG);
    [enc dispatchThreads:MTLSizeMake(count, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(w, 1u, 1u)];
}

static void enc_zero(id<MTLComputeCommandEncoder> enc, mpm_gpu_cache *c,
                     id<MTLBuffer> buf, size_t off, uint32_t words)
{
    if (words == 0u) return;
    [enc setComputePipelineState:c->pso[P_ZERO]];
    [enc setBuffer:buf offset:off atIndex:0u];
    [enc setBytes:&words length:sizeof words atIndex:1u];
    enc_1d(enc, c->pso[P_ZERO], div_up(words, 4u));
}

static void enc_fin(id<MTLComputeCommandEncoder> enc, mpm_gpu_cache *c,
                    BmMpmScratch *sc, id<MTLBuffer> sum, size_t so,
                    uint32_t items, int binned, uint32_t nbricks)
{
    if (sum == nil) return;
    mpm_gp gp;
    memset(&gp, 0, sizeof gp);
    gp.items = items;
    gp.has_order = binned ? 1u : 0u;
    gp.nbricks = nbricks;
    [enc setComputePipelineState:c->pso[P_FIN]];
    [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:0u];
    [enc setBuffer:sum offset:so atIndex:1u];
    [enc setBuffer:binned ? sc->_priv[SC_OFF] : c->ro_dummy
            offset:0u
           atIndex:2u];
    [enc setBytes:&gp length:sizeof gp atIndex:3u];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

// A buffer slot: buffer, byte offset, and the bytes the op touches.
typedef struct mref {
    __unsafe_unretained id<MTLBuffer> b;
    size_t off, len;
} mref;

static inline mref mr(id<MTLBuffer> b, size_t off, size_t len)
{
    mref r = {b, off, len};
    return r;
}

static inline id<MTLBuffer> rd_or(mpm_gpu_cache *c, mref r)
{
    return r.b != nil ? r.b : c->ro_dummy;
}

static inline size_t rd_off(mref r) { return r.b != nil ? r.off : 0u; }

static inline id<MTLBuffer> wr_or(BmMpmScratch *sc, mref r)
{
    return r.b != nil ? r.b : sc->_priv[SC_SINK];
}

// ---- Constitutive update ----

typedef struct cons_args {
    mref f, pin, fo, pout, tau;
} cons_args;

static bm_status cons_core(bm_gpu_mpm *ctx, id<MTLCommandBuffer> cb,
                           BmMpmScratch *sc, uint32_t n, const cons_args *a,
                           const bm_mpm_material *mat, id<MTLBuffer> sum,
                           size_t so)
{
    mpm_gpu_cache *c = lazy_cache_get(ctx);
    if (!base_fits(c) || !fits(c, P_CONS, MPM_EW_TG)) return BM_ERR_METAL;
    mpm_gp gp;
    memset(&gp, 0, sizeof gp);
    gp.n = n;
    gp_mat(&gp, mat);
    gp.has_pout = a->pout.b != nil ? 1u : 0u;
    gp.has_pin = (a->pin.b != nil &&
                  (mat->model != BM_MPM_FIXED_COROTATED || gp.has_pout))
                     ? 1u
                     : 0u;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, c, sc->_priv[SC_ACC], 0u, 4u);
    if (n > 0u) {
        [enc setComputePipelineState:c->pso[P_CONS]];
        [enc setBuffer:a->f.b offset:a->f.off atIndex:0u];
        [enc setBuffer:rd_or(c, a->pin) offset:rd_off(a->pin) atIndex:1u];
        [enc setBuffer:a->fo.b offset:a->fo.off atIndex:2u];
        [enc setBuffer:wr_or(sc, a->pout) offset:rd_off(a->pout) atIndex:3u];
        [enc setBuffer:a->tau.b offset:a->tau.off atIndex:4u];
        [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:5u];
        [enc setBytes:&gp length:sizeof gp atIndex:6u];
        enc_1d(enc, c->pso[P_CONS], n);
    }
    enc_fin(enc, c, sc, sum, so, n, 0, 0u);
    [enc endEncoding];
    return BM_OK;
}

// ---- P2G ----

typedef struct p2g_args {
    mref x, v, c, tau, f, pl, grid;
} p2g_args;

// Clears grid planes [z0, z1), bins the particles with base z in [zlo, zhi)
// into bricks, and scatters them through threadgroup tiles. gp carries the
// mode, material, and transfer constants.
static void enc_p2g_body(id<MTLComputeCommandEncoder> enc, mpm_gpu_cache *c,
                         BmMpmScratch *sc, mpm_gp *gp, const p2g_args *a,
                         uint32_t z0, uint32_t z1, int check_finite)
{
    const uint32_t nb = gp->nbricks;
    const size_t plane = (size_t)gp->nx * gp->ny;
    const uint32_t wb = tg_width(c->pso[P_BRICK], MPM_BRICK_TG);
    const uint32_t ws = tg_width(c->pso[P_SCAN], MPM_SCAN_TG);
    gp->kchunk = wb * MPM_KCHUNK_PER_THREAD;
    enc_zero(enc, c, sc->_priv[SC_CNT], 0u, nb);
    enc_zero(enc, c, a->grid.b, a->grid.off + (size_t)z0 * plane * 16u,
             (uint32_t)((size_t)(z1 - z0) * plane * 4u));
    if (gp->n == 0u) return;
    [enc setComputePipelineState:c->pso[P_COUNT]];
    [enc setBuffer:a->x.b offset:a->x.off atIndex:0u];
    [enc setBuffer:sc->_priv[SC_BR] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[SC_CNT] offset:0u atIndex:2u];
    [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:3u];
    [enc setBytes:gp length:sizeof *gp atIndex:4u];
    enc_1d(enc, c->pso[P_COUNT], gp->n);
    [enc setComputePipelineState:c->pso[P_SCAN]];
    [enc setBuffer:sc->_priv[SC_CNT] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[SC_OFF] offset:0u atIndex:1u];
    [enc setBytes:gp length:sizeof *gp atIndex:2u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(ws, 1u, 1u)];
    [enc setComputePipelineState:c->pso[P_SCATTER]];
    [enc setBuffer:sc->_priv[SC_BR] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[SC_OFF] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[SC_SIDX] offset:0u atIndex:2u];
    [enc setBytes:gp length:sizeof *gp atIndex:3u];
    enc_1d(enc, c->pso[P_SCATTER], gp->n);
    [enc setComputePipelineState:c->pso[P_BRICK]];
    [enc setBuffer:a->x.b offset:a->x.off atIndex:0u];
    [enc setBuffer:a->v.b offset:a->v.off atIndex:1u];
    [enc setBuffer:a->c.b offset:a->c.off atIndex:2u];
    [enc setBuffer:rd_or(c, a->tau) offset:rd_off(a->tau) atIndex:3u];
    [enc setBuffer:wr_or(sc, a->f) offset:rd_off(a->f) atIndex:4u];
    [enc setBuffer:wr_or(sc, a->pl) offset:rd_off(a->pl) atIndex:5u];
    [enc setBuffer:sc->_priv[SC_SIDX] offset:0u atIndex:6u];
    [enc setBuffer:sc->_priv[SC_OFF] offset:0u atIndex:7u];
    [enc setBuffer:a->grid.b offset:a->grid.off atIndex:8u];
    [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:9u];
    [enc setBytes:gp length:sizeof *gp atIndex:10u];
    [enc dispatchThreadgroupsWithIndirectBuffer:sc->_priv[SC_OFF]
                           indirectBufferOffset:((size_t)nb * 2u + 2u) * 4u
                          threadsPerThreadgroup:MTLSizeMake(wb, 1u, 1u)];
    if (check_finite && z1 > z0) {
        mpm_gp fp = *gp;
        fp.zlo = z0;
        fp.zhi = z1;
        [enc setComputePipelineState:c->pso[P_FINITE]];
        [enc setBuffer:a->grid.b offset:a->grid.off atIndex:0u];
        [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:1u];
        [enc setBytes:&fp length:sizeof fp atIndex:2u];
        enc_1d(enc, c->pso[P_FINITE], (uint32_t)((size_t)(z1 - z0) * plane));
    }
}

static void gp_p2g(mpm_gp *gp, uint32_t n, const bm_mpm_p2g_params *p)
{
    memset(gp, 0, sizeof *gp);
    gp_geo(gp, &p->grid);
    gp->n = n;
    gp->mass = p->p_mass;
    gp->dt = p->dt;
    gp->coef = -p->dt * p->p_vol * 4.0f * gp->inv_dx * gp->inv_dx;
}

// GPU share of P2G: particles with base z below zs (all when zs >= nz - 2),
// grid planes [0, min(zs + 2, nz)).
static bm_status p2g_core(bm_gpu_mpm *ctx, id<MTLCommandBuffer> cb,
                          BmMpmScratch *sc, uint32_t n, const p2g_args *a,
                          const bm_mpm_p2g_params *p, uint32_t zs,
                          id<MTLBuffer> sum, size_t so)
{
    mpm_gpu_cache *c = lazy_cache_get(ctx);
    if (!base_fits(c) || !p2g_fits(c)) return BM_ERR_METAL;
    mpm_gp gp;
    gp_p2g(&gp, n, p);
    gp.mode = a->tau.b != nil ? 1u : 0u;
    const uint32_t nzb = p->grid.nz - 2u;
    gp.zlo = 0u;
    gp.zhi = zs < nzb ? zs : nzb;
    const uint32_t z1 = zs < nzb ? zs + 2u : p->grid.nz;
    const int chk = !p2g_bounded(n, p->p_mass, gp.coef, p->grid.dx,
                                 a->tau.b != nil);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, c, sc->_priv[SC_ACC], 0u, 4u);
    enc_p2g_body(enc, c, sc, &gp, a, 0u, z1, chk);
    enc_fin(enc, c, sc, sum, so, 0u, n > 0u, gp.nbricks);
    [enc endEncoding];
    return BM_OK;
}

// ---- Grid update ----

static void enc_grid_op(id<MTLComputeCommandEncoder> enc, mpm_gpu_cache *c,
                        BmMpmScratch *sc, const mpm_gp *gp,
                        const mpm_coll_p *cl, mref gin, mref gout)
{
    const uint32_t cnt = (gp->zhi - gp->zlo) * gp->nx * gp->ny;
    if (cnt == 0u) return;
    [enc setComputePipelineState:c->pso[P_GRID]];
    [enc setBuffer:gin.b offset:gin.off atIndex:0u];
    [enc setBuffer:gout.b offset:gout.off atIndex:1u];
    [enc setBytes:cl length:BM_MPM_MAX_COLLIDERS * sizeof(mpm_coll_p)
          atIndex:2u];
    [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:3u];
    [enc setBytes:gp length:sizeof *gp atIndex:4u];
    enc_1d(enc, c->pso[P_GRID], cnt);
}

static bm_status grid_core(bm_gpu_mpm *ctx, id<MTLCommandBuffer> cb,
                           BmMpmScratch *sc, mref gin, mref gout,
                           const bm_mpm_grid_params *p, uint32_t z1,
                           id<MTLBuffer> sum, size_t so)
{
    mpm_gpu_cache *c = lazy_cache_get(ctx);
    if (!base_fits(c) || !fits(c, P_GRID, MPM_EW_TG)) return BM_ERR_METAL;
    mpm_gp gp;
    mpm_coll_p cl[BM_MPM_MAX_COLLIDERS];
    memset(&gp, 0, sizeof gp);
    gp_grid_op(&gp, cl, p);
    gp.zlo = 0u;
    gp.zhi = z1;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, c, sc->_priv[SC_ACC], 0u, 4u);
    enc_grid_op(enc, c, sc, &gp, cl, gin, gout);
    enc_fin(enc, c, sc, sum, so, z1 * p->grid.nx * p->grid.ny, 0, 0u);
    [enc endEncoding];
    return BM_OK;
}

// ---- G2P ----

typedef struct g2p_args {
    mref grid, x, f, pin, xo, vo, co, fo, pout;
} g2p_args;

static void gp_g2p(mpm_gp *gp, uint32_t n, const bm_mpm_grid *grid, float dt,
                   uint32_t pad)
{
    memset(gp, 0, sizeof *gp);
    gp_geo(gp, grid);
    gp->n = n;
    gp->dt = dt;
    gp->pad = pad;
}

static void enc_g2p(id<MTLComputeCommandEncoder> enc, mpm_gpu_cache *c,
                    BmMpmScratch *sc, const mpm_gp *gp, const g2p_args *a,
                    int ordered)
{
    [enc setComputePipelineState:c->pso[P_G2P]];
    [enc setBuffer:a->grid.b offset:a->grid.off atIndex:0u];
    [enc setBuffer:a->x.b offset:a->x.off atIndex:1u];
    [enc setBuffer:a->f.b offset:a->f.off atIndex:2u];
    [enc setBuffer:rd_or(c, a->pin) offset:rd_off(a->pin) atIndex:3u];
    [enc setBuffer:a->xo.b offset:a->xo.off atIndex:4u];
    [enc setBuffer:a->vo.b offset:a->vo.off atIndex:5u];
    [enc setBuffer:a->co.b offset:a->co.off atIndex:6u];
    [enc setBuffer:a->fo.b offset:a->fo.off atIndex:7u];
    [enc setBuffer:wr_or(sc, a->pout) offset:rd_off(a->pout) atIndex:8u];
    [enc setBuffer:ordered ? sc->_priv[SC_SIDX] : c->ro_dummy
            offset:0u
           atIndex:9u];
    [enc setBuffer:ordered ? sc->_priv[SC_OFF] : c->ro_dummy
            offset:0u
           atIndex:10u];
    [enc setBuffer:sc->_priv[SC_ACC] offset:0u atIndex:11u];
    [enc setBytes:gp length:sizeof *gp atIndex:12u];
    enc_1d(enc, c->pso[P_G2P], gp->n);
}

static bm_status g2p_core(bm_gpu_mpm *ctx, id<MTLCommandBuffer> cb,
                          BmMpmScratch *sc, uint32_t n, const g2p_args *a,
                          const bm_mpm_g2p_params *p, id<MTLBuffer> sum,
                          size_t so)
{
    mpm_gpu_cache *c = lazy_cache_get(ctx);
    if (!base_fits(c) || !fits(c, P_G2P, MPM_EW_TG)) return BM_ERR_METAL;
    mpm_gp gp;
    gp_g2p(&gp, n, &p->grid, p->dt, p->pad);
    if (p->flags & BM_MPM_G2P_PROJECT) {
        gp_mat(&gp, &p->mat);
        gp.mode = 1u;
        gp.has_pout = a->pout.b != nil ? 1u : 0u;
        gp.has_pin = (a->pin.b != nil &&
                      (p->mat.model != BM_MPM_FIXED_COROTATED || gp.has_pout))
                         ? 1u
                         : 0u;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, c, sc->_priv[SC_ACC], 0u, 4u);
    if (n > 0u) enc_g2p(enc, c, sc, &gp, a, 0);
    enc_fin(enc, c, sc, sum, so, n, 0, 0u);
    [enc endEncoding];
    return BM_OK;
}

// ---- Substep loop ----

typedef struct step_args {
    mref x, v, c, f, pl, grid;
} step_args;

static bm_status step_core(bm_gpu_mpm *ctx, id<MTLCommandBuffer> cb,
                           BmMpmScratch *sc, uint32_t n, const step_args *a,
                           const bm_mpm_step_params *p, id<MTLBuffer> sum,
                           size_t so)
{
    mpm_gpu_cache *c = lazy_cache_get(ctx);
    if (!base_fits(c) || !p2g_fits(c) || !fits(c, P_GRID, MPM_EW_TG) ||
        !fits(c, P_G2P, MPM_EW_TG)) {
        return BM_ERR_METAL;
    }
    const bm_mpm_grid *gr = &p->grid_op.grid;
    const bm_mpm_p2g_params pp = {*gr, p->p_mass, p->p_vol, p->grid_op.dt,
                                  0u, 0u};
    mpm_gp pg, gg, tg;
    mpm_coll_p cl[BM_MPM_MAX_COLLIDERS];
    gp_p2g(&pg, n, &pp);
    gp_mat(&pg, &p->mat);
    pg.mode = 2u;
    pg.zlo = 0u;
    pg.zhi = gr->nz - 2u;
    const int has_pl =
        a->pl.b != nil && p->mat.model != BM_MPM_FIXED_COROTATED;
    pg.has_pin = has_pl ? 1u : 0u;
    pg.has_pout = has_pl ? 1u : 0u;
    memset(&gg, 0, sizeof gg);
    gp_grid_op(&gg, cl, &p->grid_op);
    gg.zlo = 0u;
    gg.zhi = gr->nz;
    gp_g2p(&tg, n, gr, p->grid_op.dt, p->grid_op.pad);
    tg.has_order = 1u;
    const int chk = !p2g_bounded(n, p->p_mass, pg.coef, gr->dx, 1);
    const p2g_args pa = {a->x, a->v, a->c, mr(nil, 0u, 0u), a->f,
                         has_pl ? a->pl : mr(nil, 0u, 0u), a->grid};
    const g2p_args ga = {a->grid, a->x, a->f, mr(nil, 0u, 0u), a->x, a->v,
                         a->c, a->f, mr(nil, 0u, 0u)};
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, c, sc->_priv[SC_ACC], 0u, 4u);
    for (uint32_t s = 0u; s < p->n_substeps; s++) {
        enc_p2g_body(enc, c, sc, &pg, &pa, 0u, gr->nz, chk);
        enc_grid_op(enc, c, sc, &gg, cl, a->grid, a->grid);
        if (n > 0u) {
            enc_g2p(enc, c, sc, &tg, &ga, 1);
        }
    }
    enc_fin(enc, c, sc, sum, so, n, 0, 0u);
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Argument validation shared by the synchronous and encode entry points
// ---------------------------------------------------------------------------

static inline int ref_ok(mref r)
{
    return r.b == nil || check_range(r.b, r.off, r.len);
}

static inline int ref_req(mref r) { return check_range(r.b, r.off, r.len); }

static inline int ref_same(mref a, mref b)
{
    return a.b != nil && a.b == b.b && a.off == b.off && a.len == b.len;
}

// Every output pair is disjoint, and an output meets an input only as the
// exact in-place pair same[o] (an input index, or -1).
static bm_status check_alias(const mref *outs, const int *same, int no,
                             const mref *ins, int ni)
{
    for (int o = 0; o < no; o++) {
        for (int q = o + 1; q < no; q++) {
            if (bufs_overlap(outs[o].b, outs[o].off, outs[o].len, outs[q].b,
                             outs[q].off, outs[q].len)) {
                return BM_ERR_ARG;
            }
        }
        for (int i = 0; i < ni; i++) {
            if (!bufs_overlap(outs[o].b, outs[o].off, outs[o].len, ins[i].b,
                              ins[i].off, ins[i].len)) {
                continue;
            }
            if (same != NULL && same[o] == i && ref_same(outs[o], ins[i])) {
                continue;
            }
            return BM_ERR_ARG;
        }
    }
    return BM_OK;
}

static bm_status cons_validate(uint32_t n, const cons_args *a, mref sum,
                               const bm_mpm_constitutive_params *p)
{
    if (n > BM_MPM_MAX_PARTICLES) return BM_ERR_RANGE;
    if (!ref_ok(sum)) return BM_ERR_ARG;
    if (n == 0u) return BM_OK;
    if (!ref_req(a->f) || !ref_req(a->fo) || !ref_req(a->tau) ||
        !ref_ok(a->pin) || !ref_ok(a->pout)) {
        return BM_ERR_ARG;
    }
    if (plastic_needed(p->mat.model) &&
        (a->pin.b == nil || a->pout.b == nil)) {
        return BM_ERR_ARG;
    }
    if (p->mat.model == BM_MPM_FIXED_COROTATED && a->pout.b != nil &&
        a->pin.b == nil) {
        return BM_ERR_ARG;
    }
    const mref outs[4] = {a->fo, a->pout, a->tau, sum};
    const int same[4] = {0, 1, -1, -1};
    const mref ins[2] = {a->f, a->pin};
    return check_alias(outs, same, 4, ins, 2);
}

static bm_status p2g_validate(uint32_t n, const p2g_args *a, mref sum)
{
    if (n > BM_MPM_MAX_PARTICLES) return BM_ERR_RANGE;
    if (!ref_req(a->grid) || !ref_ok(sum)) return BM_ERR_ARG;
    if (n > 0u && (!ref_req(a->x) || !ref_req(a->v) || !ref_req(a->c) ||
                   !ref_ok(a->tau))) {
        return BM_ERR_ARG;
    }
    const mref outs[2] = {a->grid, sum};
    const mref ins[4] = {a->x, a->v, a->c, a->tau};
    return check_alias(outs, NULL, 2, ins, n > 0u ? 4 : 0);
}

static bm_status grid_validate(mref gin, mref gout, mref sum)
{
    if (!ref_req(gin) || !ref_req(gout) || !ref_ok(sum)) return BM_ERR_ARG;
    const mref outs[2] = {gout, sum};
    const int same[2] = {0, -1};
    return check_alias(outs, same, 2, &gin, 1);
}

static bm_status g2p_validate(uint32_t n, const g2p_args *a, mref sum,
                              const bm_mpm_g2p_params *p)
{
    if (n > BM_MPM_MAX_PARTICLES) return BM_ERR_RANGE;
    if (!ref_req(a->grid) || !ref_ok(sum)) return BM_ERR_ARG;
    if (n == 0u) return BM_OK;
    if (!ref_req(a->x) || !ref_req(a->f) || !ref_req(a->xo) ||
        !ref_req(a->vo) || !ref_req(a->co) || !ref_req(a->fo) ||
        !ref_ok(a->pin) || !ref_ok(a->pout)) {
        return BM_ERR_ARG;
    }
    const int proj = (p->flags & BM_MPM_G2P_PROJECT) != 0u;
    if (!proj && (a->pin.b != nil || a->pout.b != nil)) return BM_ERR_ARG;
    if (proj && plastic_needed(p->mat.model) &&
        (a->pin.b == nil || a->pout.b == nil)) {
        return BM_ERR_ARG;
    }
    if (proj && p->mat.model == BM_MPM_FIXED_COROTATED &&
        a->pout.b != nil && a->pin.b == nil) {
        return BM_ERR_ARG;
    }
    const mref outs[6] = {a->xo, a->vo, a->co, a->fo, a->pout, sum};
    const int same[6] = {1, -1, -1, 2, 3, -1};
    const mref ins[4] = {a->grid, a->x, a->f, a->pin};
    return check_alias(outs, same, 6, ins, 4);
}

static bm_status step_validate(uint32_t n, const step_args *a, mref sum,
                               const bm_mpm_step_params *p)
{
    if (n > BM_MPM_MAX_PARTICLES) return BM_ERR_RANGE;
    if (!ref_req(a->grid) || !ref_ok(sum)) return BM_ERR_ARG;
    if (n > 0u) {
        if (!ref_req(a->x) || !ref_req(a->v) || !ref_req(a->c) ||
            !ref_req(a->f) || !ref_ok(a->pl)) {
            return BM_ERR_ARG;
        }
        if (plastic_needed(p->mat.model) && a->pl.b == nil) return BM_ERR_ARG;
    }
    const mref outs[7] = {a->x, a->v, a->c, a->f, a->pl, a->grid, sum};
    return check_alias(outs, NULL, 7, NULL, 0);
}

// ---------------------------------------------------------------------------
// Synchronous driver: one command buffer for the GPU share, the CPU share on
// the calling thread meanwhile, then one merged status.
// ---------------------------------------------------------------------------

typedef uint32_t (^mpm_split_fn)(double frac);
typedef double (^mpm_cost_fn)(uint32_t a, uint32_t b);
typedef bm_status (^mpm_need_fn)(uint32_t split, size_t *need);
typedef bm_status (^mpm_enc_fn)(id<MTLCommandBuffer> cb, BmMpmScratch *sc,
                                uint32_t split);
typedef bm_status (^mpm_cpu_fn)(uint32_t split);
typedef bm_status (^mpm_post_fn)(uint32_t split);

typedef struct mpm_run {
    int op;
    uint64_t key;
    uint32_t total;
    double init_frac;
    bm_mpm_mode eff;
    int timing;
} mpm_run;

// split_fn returns the GPU end: 0 runs the GPU alone (no aligned split),
// total the GPU alone; a chosen fraction <= 0 runs the CPU alone. sum_out
// receives the GPU summary words.
static bm_status mpm_drive(bm_gpu_mpm *ctx, const mpm_run *r,
                           NS_NOESCAPE mpm_split_fn split_fn,
                           NS_NOESCAPE mpm_cost_fn cost,
                           NS_NOESCAPE mpm_need_fn need_fn,
                           NS_NOESCAPE mpm_enc_fn enc_fn,
                           NS_NOESCAPE mpm_cpu_fn cpu_fn,
                           NS_NOESCAPE mpm_post_fn post_fn,
                           uint32_t *split_out, double *gpu_ns_out,
                           uint32_t *sum_out)
{
    *split_out = r->total;
    *gpu_ns_out = 0.0;
    memset(sum_out, 0, MPM_SUM_BYTES);
    pthread_mutex_lock(&ctx->lock);
    BmMpmScratch *sc = ctx->sync_scratch;
    if (!ensure_sh(sc, ctx->dev, SC_SH_STAT, MPM_SUM_BYTES)) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_MEMORY;
    }
    uint32_t split = r->total;
    int cal_wait = 0, gpu_alone = 0;
    if (r->eff == BM_MPM_HETERO) {
        cal_wait = want_hetero_cal_wait(ctx, r->op, r->key);
        const double work = cost(0u, r->total);
        const double frac =
            hetero_choose_frac(ctx, r->op, r->key, work, r->init_frac);
        const int plan = hetero_plan_for_call(ctx, r->op, r->key, work);
        if ((frac <= 0.0 || plan == PLAN_CPU) &&
            ctx->user_split_frac == 0.0f) {
            split = 0u;
        } else if (plan == PLAN_GPU) {
            split = r->total;
            gpu_alone = 1;
        } else {
            split = split_fn(frac);
            if (split == 0u) split = r->total;
        }
    }
    if (split == 0u) {
        const int adaptive =
            r->eff == BM_MPM_HETERO && ctx->user_split_frac == 0.0f;
        *split_out = 0u;
        pthread_mutex_unlock(&ctx->lock);
        const uint64_t t_c0 = bm_cpu_now_ns();
        const bm_status cst = cpu_fn(0u);
        const uint64_t wall = bm_cpu_now_ns() - t_c0;
        if (adaptive) {
            pthread_mutex_lock(&ctx->lock);
            mpm_hetero_state *tr = &ctx->hetero[r->op];
            if (cst != BM_OK) {
                if (tr->key == r->key) hetero_next_call(tr);
            } else {
                hetero_record_plan(ctx, r->op, r->key, PLAN_CPU, wall);
            }
            pthread_mutex_unlock(&ctx->lock);
        }
        return cst;
    }
    size_t need[SC_PRIV_COUNT];
    bm_status st = need_fn(split, need);
    if (st == BM_OK && !sc_prepare(sc, ctx->dev, need)) st = BM_ERR_MEMORY;
    if (st != BM_OK) {
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    st = enc_fn(cb, sc, split);
    if (st != BM_OK) {
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
    const uint32_t *stat = (const uint32_t *)sc->_sh[SC_SH_STAT].contents;
    if (split < r->total) {
        const int need_wait = (cal_wait || r->timing);
        uint64_t sig = 0ull;
        if (!need_wait) {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
        }
        const uint64_t t_wall0 = bm_cpu_now_ns();
        [cb commit];
        const uint64_t t_c0 = bm_cpu_now_ns();
        bm_status cst = cpu_fn(split);
        const uint64_t cpu_ns = bm_cpu_now_ns() - t_c0;
        double gpu_ns = 0.0;
        bm_status gst = BM_OK;
        if (need_wait) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gst = BM_ERR_GPU;
            } else if (cb.GPUEndTime > cb.GPUStartTime &&
                       cb.GPUStartTime > 0.0) {
                gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
            }
        } else {
            gst = wait_event_spin(ctx, sig);
            if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gst = BM_ERR_GPU;
            }
        }
        const uint64_t wall = bm_cpu_now_ns() - t_wall0;
        if (gst == BM_OK) {
            memcpy(sum_out, stat, MPM_SUM_BYTES);
            gst = summary_status(stat[3]);
        }
        if (gst == BM_OK && cst == BM_OK && post_fn != nil) cst = post_fn(split);
        const bm_status fst = merge_err(gst, cst);
        if (fst == BM_OK) {
            const int used_wait_ts = (sig == 0ull);
            const uint64_t lns =
                (used_wait_ts && gpu_ns > 0.0)
                    ? measure_gpu_launch_ns(cb, wall, (uint64_t)gpu_ns, cpu_ns)
                    : 0ull;
            hetero_record(ctx, r->op, r->key, cost(0u, split),
                          cost(split, r->total), (uint64_t)gpu_ns, cpu_ns, lns,
                          used_wait_ts, !cal_wait || r->timing, wall);
        }
        *split_out = split;
        *gpu_ns_out = gpu_ns;
        pthread_mutex_unlock(&ctx->lock);
        return fst;
    }
    double gpu_ns = 0.0;
    const uint64_t t_g0 = bm_cpu_now_ns();
    st = commit_and_wait_locked(ctx, cb, r->timing ? &gpu_ns : NULL);
    if (st == BM_OK) {
        memcpy(sum_out, stat, MPM_SUM_BYTES);
        st = summary_status(stat[3]);
    }
    if (st == BM_OK && gpu_alone) {
        hetero_record_plan(ctx, r->op, r->key, PLAN_GPU,
                           bm_cpu_now_ns() - t_g0);
    }
    *gpu_ns_out = gpu_ns;
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

static inline const float *fptr(id<MTLBuffer> b)
{
    return b != nil ? (const float *)b.contents : NULL;
}

static inline float *fptr_w(id<MTLBuffer> b)
{
    return b != nil ? (float *)b.contents : NULL;
}

// Mode gate shared by every synchronous call: private data never reaches
// the CPU.
static bm_status pick_mode(bm_gpu_mpm *ctx, const mref *refs, int n,
                           uint64_t work, bm_mpm_mode *eff)
{
    int priv = 0;
    for (int i = 0; i < n; i++) priv |= is_private_buf(refs[i].b);
    if ((ctx->mode == BM_MPM_CPU || ctx->mode == BM_MPM_HETERO) && priv) {
        return BM_ERR_ARG;
    }
    *eff = resolve_mode(ctx, priv, work);
    return BM_OK;
}

static void info_split(bm_mpm_info *info, uint32_t gpu, uint32_t cpu,
                       double gpu_ns)
{
    if (info == NULL) return;
    memset(info, 0, sizeof *info);
    info->gpu_items = gpu;
    info->cpu_items = cpu;
    info->gpu_ns = gpu_ns;
}

static void info_speed(bm_mpm_info *info, float vmax, float dt, float dx)
{
    if (info == NULL) return;
    info->max_speed = vmax;
    info->cfl = vmax * dt / dx;
}

static float bits_f32(uint32_t u)
{
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

// ---------------------------------------------------------------------------
// Synchronous API
// ---------------------------------------------------------------------------

bm_status bm_gpu_mpm_constitutive_f32(bm_gpu_mpm *ctx, uint32_t n,
                                      void *f_buf, void *pin_buf,
                                      void *fo_buf, void *pout_buf,
                                      void *tau_buf,
                                      const bm_mpm_constitutive_params *p,
                                      bm_mpm_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mpm_constitutive_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const size_t m9 = (size_t)n * 36u, m1 = (size_t)n * 4u;
        const cons_args a = {
            mr((__bridge id<MTLBuffer>)f_buf, 0u, m9),
            mr((__bridge id<MTLBuffer>)pin_buf, 0u, m1),
            mr((__bridge id<MTLBuffer>)fo_buf, 0u, m9),
            mr((__bridge id<MTLBuffer>)pout_buf, 0u, m1),
            mr((__bridge id<MTLBuffer>)tau_buf, 0u, m9)};
        st = cons_validate(n, &a, mr(nil, 0u, 0u), p);
        if (st != BM_OK) return st;
        info_split(info, 0u, 0u, 0.0);
        if (n == 0u) return BM_OK;
        bm_mpm_mode eff;
        const mref refs[5] = {a.f, a.pin, a.fo, a.pout, a.tau};
        st = pick_mode(ctx, refs, 5, n, &eff);
        if (st != BM_OK) return st;
        if (eff == BM_MPM_CPU) {
            st = bm_cpu_mpm_constitutive_f32(n, fptr(a.f.b), fptr(a.pin.b),
                                             fptr_w(a.fo.b), fptr_w(a.pout.b),
                                             fptr_w(a.tau.b), p);
            if (st == BM_OK) info_split(info, 0u, n, 0.0);
            return st;
        }
        const uint32_t pmask = (a.pin.b != nil ? 1u : 0u) |
                               (a.pout.b != nil ? 2u : 0u);
        const mpm_run r = {OP_CONS,
                           shape_key_mpm(n, (uint32_t)p->mat.model, pmask, 0u,
                                         0u, 0u),
                           n, 0.8, eff, info != NULL};
        uint32_t split = n, sw[BM_MPM_SUMMARY_WORDS];
        double gpu_ns = 0.0;
        st = mpm_drive(
            ctx, &r,
            ^uint32_t(double fr) {
                return compute_aligned_gpu_count(n, MPM_PART_ALIGN, fr);
            },
            ^double(uint32_t lo, uint32_t hi) { return (double)(hi - lo); },
            ^bm_status(uint32_t sp, size_t *need) {
                (void)sp;
                need_base(need);
                return BM_OK;
            },
            ^bm_status(id<MTLCommandBuffer> cb, BmMpmScratch *sc,
                       uint32_t sp) {
                return cons_core(ctx, cb, sc, sp, &a, &p->mat,
                                 sc->_sh[SC_SH_STAT], 0u);
            },
            ^bm_status(uint32_t sp) {
                return bm_cpu_mpm_constitutive_range(
                    fptr(a.f.b), fptr(a.pin.b), fptr_w(a.fo.b),
                    fptr_w(a.pout.b), fptr_w(a.tau.b), &p->mat, p->threads,
                    sp, n);
            },
            nil, &split, &gpu_ns, sw);
        if (st == BM_OK) info_split(info, split, n - split, gpu_ns);
        return st;
    }
}

bm_status bm_gpu_mpm_p2g_f32(bm_gpu_mpm *ctx, uint32_t n, void *x_buf,
                             void *v_buf, void *c_buf, void *tau_buf,
                             void *grid_buf, const bm_mpm_p2g_params *p,
                             bm_mpm_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mpm_p2g_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const uint64_t nodes = grid_nodes(&p->grid);
        const size_t m3 = (size_t)n * 12u, m9 = (size_t)n * 36u;
        const p2g_args a = {
            mr((__bridge id<MTLBuffer>)x_buf, 0u, m3),
            mr((__bridge id<MTLBuffer>)v_buf, 0u, m3),
            mr((__bridge id<MTLBuffer>)c_buf, 0u, m9),
            mr((__bridge id<MTLBuffer>)tau_buf, 0u, m9),
            mr(nil, 0u, 0u),
            mr(nil, 0u, 0u),
            mr((__bridge id<MTLBuffer>)grid_buf, 0u, (size_t)nodes * 16u)};
        st = p2g_validate(n, &a, mr(nil, 0u, 0u));
        if (st != BM_OK) return st;
        bm_mpm_mode eff;
        const mref refs[5] = {a.x, a.v, a.c, a.tau, a.grid};
        st = pick_mode(ctx, refs, 5, (uint64_t)n + nodes / 16u, &eff);
        if (st != BM_OK) return st;
        if (eff == BM_MPM_CPU) {
            st = bm_cpu_mpm_p2g_f32(n, fptr(a.x.b), fptr(a.v.b), fptr(a.c.b),
                                    fptr(a.tau.b), fptr_w(a.grid.b), p);
            if (st == BM_OK) info_split(info, 0u, n, 0.0);
            return st;
        }
        const uint32_t nzb = p->grid.nz - 2u;
        uint32_t zh[BM_MPM_MAX_GRID_DIM + 1u];
        uint32_t *pre = zh;
        memset(zh, 0, sizeof zh);
        if (eff == BM_MPM_HETERO && n > 0u) {
            uint32_t stride = n / MPM_ZHIST_SAMPLES;
            if (stride < 1u) stride = 1u;
            bm_cpu_mpm_zhist(n, fptr(a.x.b), &p->grid, stride, zh + 1);
            for (uint32_t z = 0u; z < nzb; z++) zh[z + 1u] += zh[z];
        }
        const size_t plane = (size_t)p->grid.nx * p->grid.ny;
        const uint64_t step = cacheline_step_u64((uint64_t)plane * 16u);
        const mpm_run r = {OP_P2G,
                           shape_key_mpm(n, p->grid.nx, p->grid.ny, p->grid.nz,
                                         a.tau.b != nil ? 1u : 0u, 0u),
                           nzb, 0.75, eff, info != NULL};
        uint32_t split = nzb, sw[BM_MPM_SUMMARY_WORDS];
        double gpu_ns = 0.0;
        st = mpm_drive(
            ctx, &r,
            ^uint32_t(double fr) {
                return p2g_split_planes(pre, nzb, step, fr);
            },
            ^double(uint32_t lo, uint32_t hi) {
                return (double)(pre[hi] - pre[lo]);
            },
            ^bm_status(uint32_t sp, size_t *need) {
                need_base(need);
                need_p2g(need, n, &p->grid);
                if (sp < nzb && !ensure_host(ctx, plane * 32u)) {
                    return BM_ERR_MEMORY;
                }
                return BM_OK;
            },
            ^bm_status(id<MTLCommandBuffer> cb, BmMpmScratch *sc,
                       uint32_t sp) {
                return p2g_core(ctx, cb, sc, n, &a, p, sp,
                                sc->_sh[SC_SH_STAT], 0u);
            },
            ^bm_status(uint32_t sp) {
                return bm_cpu_mpm_p2g_zpart(
                    n, fptr(a.x.b), fptr(a.v.b), fptr(a.c.b), fptr(a.tau.b),
                    fptr_w(a.grid.b),
                    sp > 0u ? (float *)ctx->host_scratch : NULL, p, sp);
            },
            ^bm_status(uint32_t sp) {
                float *g = fptr_w(a.grid.b);
                bm_cpu_mpm_halo_add(g, (const float *)ctx->host_scratch,
                                    &p->grid, sp);
                const float *h = g + (size_t)sp * plane * 4u;
                for (size_t i = 0u; i < plane * 8u; i++) {
                    if (!isfinite(h[i])) return BM_ERR_NONFINITE;
                }
                return BM_OK;
            },
            &split, &gpu_ns, sw);
        if (st == BM_OK) {
            const uint32_t g = split > 0u ? sw[0] : 0u;
            info_split(info, g, n - g, gpu_ns);
        }
        return st;
    }
}

bm_status bm_gpu_mpm_grid_op_f32(bm_gpu_mpm *ctx, void *gin_buf,
                                 void *gout_buf,
                                 const bm_mpm_grid_params *p,
                                 bm_mpm_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mpm_grid_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const uint64_t nodes = grid_nodes(&p->grid);
        const mref gin = mr((__bridge id<MTLBuffer>)gin_buf, 0u,
                            (size_t)nodes * 16u);
        const mref gout = mr((__bridge id<MTLBuffer>)gout_buf, 0u,
                             (size_t)nodes * 16u);
        st = grid_validate(gin, gout, mr(nil, 0u, 0u));
        if (st != BM_OK) return st;
        bm_mpm_mode eff;
        const mref refs[2] = {gin, gout};
        st = pick_mode(ctx, refs, 2, nodes / 8u, &eff);
        if (st != BM_OK) return st;
        if (eff == BM_MPM_CPU) {
            return bm_cpu_mpm_grid_op_f32(fptr(gin.b), fptr_w(gout.b), p,
                                          info);
        }
        const uint32_t nz = p->grid.nz;
        const uint32_t plane = p->grid.nx * p->grid.ny;
        const uint64_t step = cacheline_step_u64((uint64_t)plane * 16u);
        const mpm_run r = {OP_GRID,
                           shape_key_mpm(p->grid.nx, p->grid.ny, nz,
                                         p->n_colliders, (uint32_t)p->wall,
                                         p->pad),
                           nz, 0.7, eff, info != NULL};
        uint32_t split = nz, sw[BM_MPM_SUMMARY_WORDS];
        double gpu_ns = 0.0;
        __block float cpu_vmax = 0.0f;
        st = mpm_drive(
            ctx, &r,
            ^uint32_t(double fr) {
                return compute_aligned_gpu_count(nz, step, fr);
            },
            ^double(uint32_t lo, uint32_t hi) { return (double)(hi - lo); },
            ^bm_status(uint32_t sp, size_t *need) {
                (void)sp;
                need_base(need);
                return BM_OK;
            },
            ^bm_status(id<MTLCommandBuffer> cb, BmMpmScratch *sc,
                       uint32_t sp) {
                return grid_core(ctx, cb, sc, gin, gout, p, sp,
                                 sc->_sh[SC_SH_STAT], 0u);
            },
            ^bm_status(uint32_t sp) {
                return bm_cpu_mpm_grid_op_planes(fptr(gin.b), fptr_w(gout.b),
                                                 p, p->threads, sp, nz,
                                                 &cpu_vmax);
            },
            nil, &split, &gpu_ns, sw);
        if (st != BM_OK) return st;
        float vmax = split < nz ? cpu_vmax : 0.0f;
        if (split > 0u) {
            const float gv = bits_f32(sw[2]);
            if (gv > vmax) vmax = gv;
        }
        if (!isfinite(vmax)) return BM_ERR_NONFINITE;
        info_split(info, split * plane, (nz - split) * plane, gpu_ns);
        info_speed(info, vmax, p->dt, p->grid.dx);
        return BM_OK;
    }
}

static void g2p_refs(g2p_args *a, uint32_t n, const bm_mpm_grid *g,
                     void *grid, void *x, void *f, void *pin, void *xo,
                     void *vo, void *co, void *fo, void *pout)
{
    const size_t m3 = (size_t)n * 12u, m9 = (size_t)n * 36u,
                 m1 = (size_t)n * 4u;
    a->grid = mr((__bridge id<MTLBuffer>)grid, 0u,
                 (size_t)grid_nodes(g) * 16u);
    a->x = mr((__bridge id<MTLBuffer>)x, 0u, m3);
    a->f = mr((__bridge id<MTLBuffer>)f, 0u, m9);
    a->pin = mr((__bridge id<MTLBuffer>)pin, 0u, m1);
    a->xo = mr((__bridge id<MTLBuffer>)xo, 0u, m3);
    a->vo = mr((__bridge id<MTLBuffer>)vo, 0u, m3);
    a->co = mr((__bridge id<MTLBuffer>)co, 0u, m9);
    a->fo = mr((__bridge id<MTLBuffer>)fo, 0u, m9);
    a->pout = mr((__bridge id<MTLBuffer>)pout, 0u, m1);
}

bm_status bm_gpu_mpm_g2p_f32(bm_gpu_mpm *ctx, uint32_t n, void *grid_buf,
                             void *x_buf, void *f_buf, void *pin_buf,
                             void *xo_buf, void *vo_buf, void *co_buf,
                             void *fo_buf, void *pout_buf,
                             const bm_mpm_g2p_params *p, bm_mpm_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mpm_g2p_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        g2p_args a;
        g2p_refs(&a, n, &p->grid, grid_buf, x_buf, f_buf, pin_buf, xo_buf,
                 vo_buf, co_buf, fo_buf, pout_buf);
        st = g2p_validate(n, &a, mr(nil, 0u, 0u), p);
        if (st != BM_OK) return st;
        info_split(info, 0u, 0u, 0.0);
        if (n == 0u) return BM_OK;
        bm_mpm_mode eff;
        const mref refs[9] = {a.grid, a.x,  a.f,  a.pin, a.xo,
                              a.vo,   a.co, a.fo, a.pout};
        st = pick_mode(ctx, refs, 9, n, &eff);
        if (st != BM_OK) return st;
        if (eff == BM_MPM_CPU) {
            st = bm_cpu_mpm_g2p_f32(n, fptr(a.grid.b), fptr(a.x.b),
                                    fptr(a.f.b), fptr(a.pin.b),
                                    fptr_w(a.xo.b), fptr_w(a.vo.b),
                                    fptr_w(a.co.b), fptr_w(a.fo.b),
                                    fptr_w(a.pout.b), p);
            if (st == BM_OK) info_split(info, 0u, n, 0.0);
            return st;
        }
        const uint32_t proj = (p->flags & BM_MPM_G2P_PROJECT) != 0u;
        const mpm_run r = {
            OP_G2P,
            shape_key_mpm(n, p->grid.nx, p->grid.ny, p->grid.nz,
                          proj | ((uint32_t)p->mat.model << 1) |
                              (a.pin.b != nil ? 16u : 0u) |
                              (a.pout.b != nil ? 32u : 0u),
                          p->pad),
            n, 0.75, eff, info != NULL};
        uint32_t split = n, sw[BM_MPM_SUMMARY_WORDS];
        double gpu_ns = 0.0;
        st = mpm_drive(
            ctx, &r,
            ^uint32_t(double fr) {
                return compute_aligned_gpu_count(n, MPM_PART_ALIGN, fr);
            },
            ^double(uint32_t lo, uint32_t hi) { return (double)(hi - lo); },
            ^bm_status(uint32_t sp, size_t *need) {
                (void)sp;
                need_base(need);
                return BM_OK;
            },
            ^bm_status(id<MTLCommandBuffer> cb, BmMpmScratch *sc,
                       uint32_t sp) {
                return g2p_core(ctx, cb, sc, sp, &a, p, sc->_sh[SC_SH_STAT],
                                0u);
            },
            ^bm_status(uint32_t sp) {
                return bm_cpu_mpm_g2p_range(
                    fptr(a.grid.b), fptr(a.x.b), fptr(a.f.b), fptr(a.pin.b),
                    fptr_w(a.xo.b), fptr_w(a.vo.b), fptr_w(a.co.b),
                    fptr_w(a.fo.b), fptr_w(a.pout.b), p, sp, n);
            },
            nil, &split, &gpu_ns, sw);
        if (st == BM_OK) info_split(info, split, n - split, gpu_ns);
        return st;
    }
}

bm_status bm_gpu_mpm_step_f32(bm_gpu_mpm *ctx, uint32_t n, void *x_buf,
                              void *v_buf, void *c_buf, void *f_buf,
                              void *pl_buf, void *grid_buf,
                              const bm_mpm_step_params *p, bm_mpm_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_mpm_step_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        const bm_mpm_grid *gr = &p->grid_op.grid;
        const size_t m3 = (size_t)n * 12u, m9 = (size_t)n * 36u;
        const step_args a = {
            mr((__bridge id<MTLBuffer>)x_buf, 0u, m3),
            mr((__bridge id<MTLBuffer>)v_buf, 0u, m3),
            mr((__bridge id<MTLBuffer>)c_buf, 0u, m9),
            mr((__bridge id<MTLBuffer>)f_buf, 0u, m9),
            mr((__bridge id<MTLBuffer>)pl_buf, 0u, (size_t)n * 4u),
            mr((__bridge id<MTLBuffer>)grid_buf, 0u,
               (size_t)grid_nodes(gr) * 16u)};
        st = step_validate(n, &a, mr(nil, 0u, 0u), p);
        if (st != BM_OK) return st;
        bm_mpm_mode eff;
        const mref refs[6] = {a.x, a.v, a.c, a.f, a.pl, a.grid};
        st = pick_mode(ctx, refs, 6, (uint64_t)n * p->n_substeps, &eff);
        if (st != BM_OK) return st;
        if (eff == BM_MPM_CPU) {
            return bm_cpu_mpm_step_f32(n, fptr_w(a.x.b), fptr_w(a.v.b),
                                       fptr_w(a.c.b), fptr_w(a.f.b),
                                       fptr_w(a.pl.b), fptr_w(a.grid.b), p,
                                       info);
        }
        const mpm_run r = {OP_P2G, 0ull, 1u, 1.0, BM_MPM_GPU, info != NULL};
        uint32_t split = 1u, sw[BM_MPM_SUMMARY_WORDS];
        double gpu_ns = 0.0;
        st = mpm_drive(
            ctx, &r, ^uint32_t(double fr) {
                (void)fr;
                return 1u;
            },
            ^double(uint32_t lo, uint32_t hi) { return (double)(hi - lo); },
            ^bm_status(uint32_t sp, size_t *need) {
                (void)sp;
                need_base(need);
                need_p2g(need, n, gr);
                return BM_OK;
            },
            ^bm_status(id<MTLCommandBuffer> cb, BmMpmScratch *sc,
                       uint32_t sp) {
                (void)sp;
                return step_core(ctx, cb, sc, n, &a, p, sc->_sh[SC_SH_STAT],
                                 0u);
            },
            ^bm_status(uint32_t sp) {
                (void)sp;
                return BM_ERR_ARG;
            },
            nil, &split, &gpu_ns, sw);
        if (st != BM_OK) return st;
        const float vmax = bits_f32(sw[2]);
        if (!isfinite(vmax)) return BM_ERR_NONFINITE;
        info_split(info, n, 0u, gpu_ns);
        info_speed(info, vmax, p->grid_op.dt, gr->dx);
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Encode API: validate, take a pool slot, size its scratch, encode, then
// signal the slot's event so the pool reuses it only after the GPU is done.
// ---------------------------------------------------------------------------

typedef bm_status (^mpm_slot_enc_fn)(BmMpmScratch *sc);

static bm_status encode_with_slot(bm_gpu_mpm *ctx, id<MTLCommandBuffer> cb,
                                  const size_t *need,
                                  NS_NOESCAPE mpm_slot_enc_fn fn)
{
    BmMpmScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    bm_status st = sc_prepare(sc, ctx->dev, need) ? BM_OK : BM_ERR_MEMORY;
    if (st == BM_OK) st = fn(sc);
    if (st == BM_OK) {
        sc.doneSig += 1u;
        [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

bm_status bm_gpu_mpm_constitutive_f32_encode(
    bm_gpu_mpm *ctx, void *cb_ptr, uint32_t n, void *f_buf, size_t f_off,
    void *pin_buf, size_t pin_off, void *fo_buf, size_t fo_off, void *pout_buf,
    size_t pout_off, void *tau_buf, size_t tau_off, void *summary_buf,
    size_t summary_off, const bm_mpm_constitutive_params *p)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_mpm_constitutive_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        const size_t m9 = (size_t)n * 36u, m1 = (size_t)n * 4u;
        const cons_args a = {
            mr((__bridge id<MTLBuffer>)f_buf, f_off, m9),
            mr((__bridge id<MTLBuffer>)pin_buf, pin_off, m1),
            mr((__bridge id<MTLBuffer>)fo_buf, fo_off, m9),
            mr((__bridge id<MTLBuffer>)pout_buf, pout_off, m1),
            mr((__bridge id<MTLBuffer>)tau_buf, tau_off, m9)};
        const mref sum = mr((__bridge id<MTLBuffer>)summary_buf, summary_off,
                            MPM_SUM_BYTES);
        st = cons_validate(n, &a, sum, p);
        if (st != BM_OK) return st;
        size_t need[SC_PRIV_COUNT];
        need_base(need);
        return encode_with_slot(ctx, cb, need, ^bm_status(BmMpmScratch *sc) {
            return cons_core(ctx, cb, sc, n, &a, &p->mat, sum.b, sum.off);
        });
    }
}

bm_status bm_gpu_mpm_p2g_f32_encode(bm_gpu_mpm *ctx, void *cb_ptr, uint32_t n,
                                    void *x_buf, size_t x_off, void *v_buf,
                                    size_t v_off, void *c_buf, size_t c_off,
                                    void *tau_buf, size_t tau_off,
                                    void *grid_buf, size_t grid_off,
                                    void *summary_buf, size_t summary_off,
                                    const bm_mpm_p2g_params *p)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_mpm_p2g_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        const size_t m3 = (size_t)n * 12u, m9 = (size_t)n * 36u;
        const p2g_args a = {
            mr((__bridge id<MTLBuffer>)x_buf, x_off, m3),
            mr((__bridge id<MTLBuffer>)v_buf, v_off, m3),
            mr((__bridge id<MTLBuffer>)c_buf, c_off, m9),
            mr((__bridge id<MTLBuffer>)tau_buf, tau_off, m9),
            mr(nil, 0u, 0u),
            mr(nil, 0u, 0u),
            mr((__bridge id<MTLBuffer>)grid_buf, grid_off,
               (size_t)grid_nodes(&p->grid) * 16u)};
        const mref sum = mr((__bridge id<MTLBuffer>)summary_buf, summary_off,
                            MPM_SUM_BYTES);
        st = p2g_validate(n, &a, sum);
        if (st != BM_OK) return st;
        size_t need[SC_PRIV_COUNT];
        need_base(need);
        need_p2g(need, n, &p->grid);
        return encode_with_slot(ctx, cb, need, ^bm_status(BmMpmScratch *sc) {
            return p2g_core(ctx, cb, sc, n, &a, p, p->grid.nz, sum.b,
                            sum.off);
        });
    }
}

bm_status bm_gpu_mpm_grid_op_f32_encode(bm_gpu_mpm *ctx, void *cb_ptr,
                                        void *gin_buf, size_t gin_off,
                                        void *gout_buf, size_t gout_off,
                                        void *summary_buf, size_t summary_off,
                                        const bm_mpm_grid_params *p)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_mpm_grid_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        const size_t gb = (size_t)grid_nodes(&p->grid) * 16u;
        const mref gin = mr((__bridge id<MTLBuffer>)gin_buf, gin_off, gb);
        const mref gout = mr((__bridge id<MTLBuffer>)gout_buf, gout_off, gb);
        const mref sum = mr((__bridge id<MTLBuffer>)summary_buf, summary_off,
                            MPM_SUM_BYTES);
        st = grid_validate(gin, gout, sum);
        if (st != BM_OK) return st;
        size_t need[SC_PRIV_COUNT];
        need_base(need);
        return encode_with_slot(ctx, cb, need, ^bm_status(BmMpmScratch *sc) {
            return grid_core(ctx, cb, sc, gin, gout, p, p->grid.nz, sum.b,
                             sum.off);
        });
    }
}

bm_status bm_gpu_mpm_g2p_f32_encode(
    bm_gpu_mpm *ctx, void *cb_ptr, uint32_t n, void *grid_buf, size_t grid_off,
    void *x_buf, size_t x_off, void *f_buf, size_t f_off, void *pin_buf,
    size_t pin_off, void *xo_buf, size_t xo_off, void *vo_buf, size_t vo_off,
    void *co_buf, size_t co_off, void *fo_buf, size_t fo_off, void *pout_buf,
    size_t pout_off, void *summary_buf, size_t summary_off,
    const bm_mpm_g2p_params *p)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_mpm_g2p_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        g2p_args a;
        g2p_refs(&a, n, &p->grid, grid_buf, x_buf, f_buf, pin_buf, xo_buf,
                 vo_buf, co_buf, fo_buf, pout_buf);
        a.grid.off = grid_off;
        a.x.off = x_off;
        a.f.off = f_off;
        a.pin.off = pin_off;
        a.xo.off = xo_off;
        a.vo.off = vo_off;
        a.co.off = co_off;
        a.fo.off = fo_off;
        a.pout.off = pout_off;
        const mref sum = mr((__bridge id<MTLBuffer>)summary_buf, summary_off,
                            MPM_SUM_BYTES);
        st = g2p_validate(n, &a, sum, p);
        if (st != BM_OK) return st;
        size_t need[SC_PRIV_COUNT];
        need_base(need);
        return encode_with_slot(ctx, cb, need, ^bm_status(BmMpmScratch *sc) {
            return g2p_core(ctx, cb, sc, n, &a, p, sum.b, sum.off);
        });
    }
}

bm_status bm_gpu_mpm_step_f32_encode(
    bm_gpu_mpm *ctx, void *cb_ptr, uint32_t n, void *x_buf, size_t x_off,
    void *v_buf, size_t v_off, void *c_buf, size_t c_off, void *f_buf,
    size_t f_off, void *pl_buf, size_t pl_off, void *grid_buf, size_t grid_off,
    void *summary_buf, size_t summary_off, const bm_mpm_step_params *p)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_mpm_step_params_check(p);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        const bm_mpm_grid *gr = &p->grid_op.grid;
        const size_t m3 = (size_t)n * 12u, m9 = (size_t)n * 36u;
        const step_args a = {
            mr((__bridge id<MTLBuffer>)x_buf, x_off, m3),
            mr((__bridge id<MTLBuffer>)v_buf, v_off, m3),
            mr((__bridge id<MTLBuffer>)c_buf, c_off, m9),
            mr((__bridge id<MTLBuffer>)f_buf, f_off, m9),
            mr((__bridge id<MTLBuffer>)pl_buf, pl_off, (size_t)n * 4u),
            mr((__bridge id<MTLBuffer>)grid_buf, grid_off,
               (size_t)grid_nodes(gr) * 16u)};
        const mref sum = mr((__bridge id<MTLBuffer>)summary_buf, summary_off,
                            MPM_SUM_BYTES);
        st = step_validate(n, &a, sum, p);
        if (st != BM_OK) return st;
        size_t need[SC_PRIV_COUNT];
        need_base(need);
        need_p2g(need, n, gr);
        return encode_with_slot(ctx, cb, need, ^bm_status(BmMpmScratch *sc) {
            return step_core(ctx, cb, sc, n, &a, p, sum.b, sum.off);
        });
    }
}
