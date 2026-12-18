// SPDX-License-Identifier: Apache-2.0
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/mhd.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

#define MHD_ERR_NF 1u
#define MHD_ERR_RANGE 2u
#define MHD_WENO_EPS 1.0e-30f
#define MHD_DEGEN_REL 1.0e-6f
#define MHD_DIV_TINY 1.0e-30f
#define MHD_SCRATCH_SLOTS 4

// ---------------------------------------------------------------------------
// Validation helpers
// ---------------------------------------------------------------------------

static inline bm_status emask_to_status(uint32_t e)
{
    if (e & MHD_ERR_NF) return BM_ERR_NONFINITE;
    if (e & MHD_ERR_RANGE) return BM_ERR_RANGE;
    return BM_OK;
}

static inline int gamma_ok(float g)
{
    return isfinite(g) && g > 1.0f && g <= 5.0f;
}

uint32_t bm_mhd_solver_nvars(bm_mhd_solver solver)
{
    if (solver == BM_MHD_HLLC) return BM_MHD_EULER_VARS;
    if (solver == BM_MHD_HLLD) return BM_MHD_MHD_VARS;
    return 0u;
}

uint64_t bm_mhd_face_count(uint32_t nx, uint32_t ny, uint32_t nz)
{
    if (nx == 0u || ny == 0u || nz == 0u) return 0u;
    const uint64_t x = nx, y = ny, z = nz;
    if (y > (uint64_t)UINT32_MAX / (x + 1u)) return 0u;
    const uint64_t xy1 = (x + 1u) * y;
    if (z > (uint64_t)UINT32_MAX / xy1) return 0u;
    const uint64_t f0 = xy1 * z;
    if (x > (uint64_t)UINT32_MAX / (y + 1u)) return 0u;
    const uint64_t xy2 = x * (y + 1u);
    if (z > (uint64_t)UINT32_MAX / xy2) return 0u;
    const uint64_t f1 = xy2 * z;
    if (x > (uint64_t)UINT32_MAX / y) return 0u;
    const uint64_t xy3 = x * y;
    if (z + 1u > (uint64_t)UINT32_MAX / xy3) return 0u;
    const uint64_t f2 = xy3 * (z + 1u);
    if (f0 > (uint64_t)UINT32_MAX - f1) return 0u;
    if (f0 + f1 > (uint64_t)UINT32_MAX - f2) return 0u;
    return f0 + f1 + f2;
}

static inline int dims_ok(uint32_t nx, uint32_t ny, uint32_t nz)
{
    if (nx == 0u || ny == 0u || nz == 0u) return 0;
    if (nx > BM_MHD_MAX_DIM || ny > BM_MHD_MAX_DIM || nz > BM_MHD_MAX_DIM) {
        return 0;
    }
    return (uint64_t)nx * ny * nz <= (uint64_t)BM_MHD_MAX_CELLS;
}

uint64_t bm_mhd_recon_face_count(const bm_mhd_reconstruct_params *p)
{
    if (p == NULL || p->axis > 2u || !dims_ok(p->nx, p->ny, p->nz)) return 0u;
    uint64_t e[3] = {p->nx, p->ny, p->nz};
    e[p->axis] += 1u;
    return e[0] * e[1] * e[2];
}

bm_status bm_mhd_riemann_params_check(const bm_mhd_riemann_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u) return BM_ERR_ARG;
    if (p->solver != BM_MHD_HLLC && p->solver != BM_MHD_HLLD) {
        return BM_ERR_ARG;
    }
    if (p->wave_speed != BM_MHD_WAVE_EINFELDT &&
        p->wave_speed != BM_MHD_WAVE_DAVIS) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->gamma)) return BM_ERR_NONFINITE;
    if (!gamma_ok(p->gamma)) return BM_ERR_RANGE;
    if (p->n == 0u || p->n > BM_MHD_MAX_N) return BM_ERR_RANGE;
    if (p->threads > BM_MHD_MAX_THREADS) return BM_ERR_RANGE;
    return BM_OK;
}

static inline int recon_ok(bm_mhd_recon r)
{
    return r == BM_MHD_RECON_WENO5Z || r == BM_MHD_RECON_MUSCL_MC ||
           r == BM_MHD_RECON_MUSCL_MINMOD || r == BM_MHD_RECON_MUSCL_VANLEER;
}

static inline int bc_ok(bm_mhd_bc b)
{
    return b == BM_MHD_BC_PERIODIC || b == BM_MHD_BC_OUTFLOW ||
           b == BM_MHD_BC_REFLECT;
}

bm_status bm_mhd_reconstruct_params_check(const bm_mhd_reconstruct_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u || !recon_ok(p->method) || !bc_ok(p->bc)) {
        return BM_ERR_ARG;
    }
    if (p->axis > 2u) return BM_ERR_ARG;
    if (p->n_var == 0u || p->n_var > BM_MHD_MAX_VARS) return BM_ERR_RANGE;
    if ((p->odd_var_mask >> p->n_var) != 0u) return BM_ERR_ARG;
    if (!dims_ok(p->nx, p->ny, p->nz)) return BM_ERR_RANGE;
    if (bm_mhd_recon_face_count(p) * p->n_var > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    if (p->threads > BM_MHD_MAX_THREADS) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_mhd_step_params_check(const bm_mhd_step_params *p, int is_mhd)
{
    if (p == NULL) return BM_ERR_ARG;
    const bm_mhd_grid *g = &p->grid;
    if (p->flags != 0u || !recon_ok(p->recon)) return BM_ERR_ARG;
    if (p->wave_speed != BM_MHD_WAVE_EINFELDT &&
        p->wave_speed != BM_MHD_WAVE_DAVIS) {
        return BM_ERR_ARG;
    }
    if (!bc_ok(g->bc_x) || !bc_ok(g->bc_y) || !bc_ok(g->bc_z)) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->gamma) || !isfinite(p->cfl) || !isfinite(p->dt) ||
        !isfinite(g->dx) || !isfinite(g->dy) || !isfinite(g->dz)) {
        return BM_ERR_NONFINITE;
    }
    if (!gamma_ok(p->gamma)) return BM_ERR_RANGE;
    if (p->cfl < 0.0f || p->cfl > 1.0f || p->dt < 0.0f) return BM_ERR_RANGE;
    if (!(g->dx > 0.0f) || !(g->dy > 0.0f) || !(g->dz > 0.0f)) {
        return BM_ERR_RANGE;
    }
    if (!(1.0f / g->dx < FLT_MAX) || !(1.0f / g->dy < FLT_MAX) ||
        !(1.0f / g->dz < FLT_MAX)) {
        return BM_ERR_RANGE;
    }
    if (!dims_ok(g->nx, g->ny, g->nz)) return BM_ERR_RANGE;
    if (g->n_batch == 0u || g->n_batch > BM_MHD_MAX_BATCH) return BM_ERR_RANGE;
    const uint64_t cells = (uint64_t)g->nx * g->ny * g->nz;
    if (cells * g->n_batch > (uint64_t)BM_MHD_MAX_CELLS) return BM_ERR_RANGE;
    if (p->n_steps == 0u || p->n_steps > BM_MHD_MAX_STEPS) return BM_ERR_RANGE;
    if (p->threads > BM_MHD_MAX_THREADS) return BM_ERR_RANGE;
    if (is_mhd) {
        if (g->bc_x == BM_MHD_BC_REFLECT || g->bc_y == BM_MHD_BC_REFLECT ||
            g->bc_z == BM_MHD_BC_REFLECT) {
            return BM_ERR_UNSUPPORTED;
        }
        const uint64_t nf = bm_mhd_face_count(g->nx, g->ny, g->nz);
        if (nf == 0u || nf * g->n_batch > (uint64_t)UINT32_MAX) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

static inline uint32_t choose_threads(uint32_t req, uint64_t work)
{
    uint32_t t = req == 0u ? 10u : req;
    if (t > BM_SME_MAX_THREADS) t = BM_SME_MAX_THREADS;
    if (work < (uint64_t)t) t = (uint32_t)work;
    return t == 0u ? 1u : t;
}

static inline void part_range(uint64_t n, uint32_t parts, uint32_t p,
                              uint64_t *lo, uint64_t *hi)
{
    *lo = n * p / parts;
    *hi = n * (p + 1u) / parts;
}

// ---------------------------------------------------------------------------
// Pointwise physics: rotated primitive states, HLLC, HLLD, reconstruction
// ---------------------------------------------------------------------------

typedef struct mhd_prim {
    float r, vn, vt1, vt2, p, bn, bt1, bt2;
} mhd_prim;

typedef struct mhd_flux {
    float fr, fmn, fmt1, fmt2, fe, fbt1, fbt2;
} mhd_flux;

static inline float fast_speed(float g, float p, float r, float bn, float b2)
{
    const float a2 = g * p / r;
    const float s = a2 + b2 / r;
    const float q = 4.0f * (a2 / s) * ((bn * bn / r) / s);
    const float cf2 = 0.5f * s * (1.0f + sqrtf(fmaxf(1.0f - q, 0.0f)));
    return sqrtf(cf2);
}

static inline float euler_energy(const mhd_prim *s, float gm1inv)
{
    return s->p * gm1inv +
           0.5f * s->r * (s->vn * s->vn + s->vt1 * s->vt1 + s->vt2 * s->vt2);
}

static inline void euler_phys_flux(const mhd_prim *s, float e, mhd_flux *f)
{
    const float m = s->r * s->vn;
    f->fr = m;
    f->fmn = m * s->vn + s->p;
    f->fmt1 = m * s->vt1;
    f->fmt2 = m * s->vt2;
    f->fe = (e + s->p) * s->vn;
    f->fbt1 = 0.0f;
    f->fbt2 = 0.0f;
}

static inline void hllc_star(const mhd_prim *s, float e, float S, float SM,
                             float ps, mhd_flux *f)
{
    euler_phys_flux(s, e, f);
    const float d = s->r * (S - s->vn);
    const float rs = d / (S - SM);
    const float es = ((S - s->vn) * e - s->p * s->vn + ps * SM) / (S - SM);
    f->fr += S * (rs - s->r);
    f->fmn += S * (rs * SM - s->r * s->vn);
    f->fmt1 += S * (rs * s->vt1 - s->r * s->vt1);
    f->fmt2 += S * (rs * s->vt2 - s->r * s->vt2);
    f->fe += S * (es - e);
}

static mhd_flux mhd_hllc(const mhd_prim *L, const mhd_prim *R, float g, int ws,
                         float *smax)
{
    const float gm1inv = 1.0f / (g - 1.0f);
    const float eL = euler_energy(L, gm1inv);
    const float eR = euler_energy(R, gm1inv);
    const float cL = sqrtf(g * L->p / L->r);
    const float cR = sqrtf(g * R->p / R->r);
    float SL, SR;
    if (ws == BM_MHD_WAVE_DAVIS) {
        SL = fminf(L->vn - cL, R->vn - cR);
        SR = fmaxf(L->vn + cL, R->vn + cR);
    } else {
        const float sl = sqrtf(L->r), sr = sqrtf(R->r);
        const float inv = 1.0f / (sl + sr);
        const float un = (sl * L->vn + sr * R->vn) * inv;
        const float u1 = (sl * L->vt1 + sr * R->vt1) * inv;
        const float u2 = (sl * L->vt2 + sr * R->vt2) * inv;
        const float hL = (eL + L->p) / L->r;
        const float hR = (eR + R->p) / R->r;
        const float h = (sl * hL + sr * hR) * inv;
        const float c2 = (g - 1.0f) * (h - 0.5f * (un * un + u1 * u1 + u2 * u2));
        const float c = sqrtf(fmaxf(c2, 0.0f));
        SL = fminf(L->vn - cL, un - c);
        SR = fmaxf(R->vn + cR, un + c);
    }
    *smax = fmaxf(fabsf(SL), fabsf(SR));
    mhd_flux f;
    if (SL >= 0.0f) {
        euler_phys_flux(L, eL, &f);
        return f;
    }
    if (SR <= 0.0f) {
        euler_phys_flux(R, eR, &f);
        return f;
    }
    const float dL = L->r * (SL - L->vn);
    const float dR = R->r * (SR - R->vn);
    const float den = dR - dL;
    const float SM = (dR * R->vn - dL * L->vn - (R->p - L->p)) / den;
    const float ps = (dR * L->p - dL * R->p + dL * dR * (R->vn - L->vn)) / den;
    if (SM >= 0.0f) {
        hllc_star(L, eL, SL, SM, ps, &f);
    } else {
        hllc_star(R, eR, SR, SM, ps, &f);
    }
    return f;
}

static inline void mhd_phys_flux(const mhd_prim *s, float e, float pt,
                                 mhd_flux *f)
{
    const float m = s->r * s->vn;
    const float vb = s->vn * s->bn + s->vt1 * s->bt1 + s->vt2 * s->bt2;
    f->fr = m;
    f->fmn = m * s->vn + pt - s->bn * s->bn;
    f->fmt1 = m * s->vt1 - s->bn * s->bt1;
    f->fmt2 = m * s->vt2 - s->bn * s->bt2;
    f->fe = (e + pt) * s->vn - s->bn * vb;
    f->fbt1 = s->bt1 * s->vn - s->bn * s->vt1;
    f->fbt2 = s->bt2 * s->vn - s->bn * s->vt2;
}

// One HLLD star state: density rs, tangential velocity and field, energy.
typedef struct hlld_star {
    float rs, vt1, vt2, bt1, bt2, es;
} hlld_star;

static inline hlld_star hlld_star_state(const mhd_prim *s, float e, float pt,
                                        float S, float SM, float pts)
{
    hlld_star o;
    const float bn = s->bn;
    const float d = s->r * (S - s->vn);
    o.rs = d / (S - SM);
    const float den = d * (S - SM) - bn * bn;
    const float mag = fabsf(d * (S - SM)) + bn * bn;
    if (fabsf(den) <= MHD_DEGEN_REL * mag) {
        o.vt1 = s->vt1;
        o.vt2 = s->vt2;
        o.bt1 = s->bt1;
        o.bt2 = s->bt2;
    } else {
        const float inv = 1.0f / den;
        const float t = bn * (SM - s->vn) * inv;
        const float fb = (d * (S - s->vn) - bn * bn) * inv;
        o.vt1 = s->vt1 - s->bt1 * t;
        o.vt2 = s->vt2 - s->bt2 * t;
        o.bt1 = s->bt1 * fb;
        o.bt2 = s->bt2 * fb;
    }
    const float vb = s->vn * bn + s->vt1 * s->bt1 + s->vt2 * s->bt2;
    const float vbs = SM * bn + o.vt1 * o.bt1 + o.vt2 * o.bt2;
    o.es = ((S - s->vn) * e - pt * s->vn + pts * SM + bn * (vb - vbs)) /
           (S - SM);
    return o;
}

// F*K = FK + SK (U*K - UK) in place on f.
static inline void hlld_add_star(const mhd_prim *s, float e, float S, float SM,
                                 const hlld_star *st, mhd_flux *f)
{
    f->fr += S * (st->rs - s->r);
    f->fmn += S * (st->rs * SM - s->r * s->vn);
    f->fmt1 += S * (st->rs * st->vt1 - s->r * s->vt1);
    f->fmt2 += S * (st->rs * st->vt2 - s->r * s->vt2);
    f->fe += S * (st->es - e);
    f->fbt1 += S * (st->bt1 - s->bt1);
    f->fbt2 += S * (st->bt2 - s->bt2);
}

static mhd_flux mhd_hlld(const mhd_prim *L, const mhd_prim *R, float g, int ws,
                         float *smax)
{
    const float gm1inv = 1.0f / (g - 1.0f);
    const float bn = L->bn;
    const float b2L = bn * bn + L->bt1 * L->bt1 + L->bt2 * L->bt2;
    const float b2R = bn * bn + R->bt1 * R->bt1 + R->bt2 * R->bt2;
    const float eL = euler_energy(L, gm1inv) + 0.5f * b2L;
    const float eR = euler_energy(R, gm1inv) + 0.5f * b2R;
    const float ptL = L->p + 0.5f * b2L;
    const float ptR = R->p + 0.5f * b2R;
    const float cfL = fast_speed(g, L->p, L->r, bn, b2L);
    const float cfR = fast_speed(g, R->p, R->r, bn, b2R);
    float SL, SR;
    if (ws == BM_MHD_WAVE_DAVIS) {
        SL = fminf(L->vn - cfL, R->vn - cfR);
        SR = fmaxf(L->vn + cfL, R->vn + cfR);
    } else {
        const float cmax = fmaxf(cfL, cfR);
        SL = fminf(L->vn, R->vn) - cmax;
        SR = fmaxf(L->vn, R->vn) + cmax;
    }
    *smax = fmaxf(fabsf(SL), fabsf(SR));
    mhd_flux f;
    if (SL >= 0.0f) {
        mhd_phys_flux(L, eL, ptL, &f);
        return f;
    }
    if (SR <= 0.0f) {
        mhd_phys_flux(R, eR, ptR, &f);
        return f;
    }
    const float dL = L->r * (SL - L->vn);
    const float dR = R->r * (SR - R->vn);
    const float den = dR - dL;
    const float SM = (dR * R->vn - dL * L->vn - (ptR - ptL)) / den;
    const float pts = (dR * ptL - dL * ptR + dL * dR * (R->vn - L->vn)) / den;
    const hlld_star sL = hlld_star_state(L, eL, ptL, SL, SM, pts);
    const hlld_star sR = hlld_star_state(R, eR, ptR, SR, SM, pts);
    const float sqL = sqrtf(sL.rs), sqR = sqrtf(sR.rs);
    const float abn = fabsf(bn);
    const float SLs = SM - abn / sqL;
    const float SRs = SM + abn / sqR;
    if (SLs >= 0.0f) {
        mhd_phys_flux(L, eL, ptL, &f);
        hlld_add_star(L, eL, SL, SM, &sL, &f);
        return f;
    }
    if (SRs <= 0.0f) {
        mhd_phys_flux(R, eR, ptR, &f);
        hlld_add_star(R, eR, SR, SM, &sR, &f);
        return f;
    }
    const float sgn = bn >= 0.0f ? 1.0f : -1.0f;
    const float isum = 1.0f / (sqL + sqR);
    const float vt1s = (sqL * sL.vt1 + sqR * sR.vt1 + (sR.bt1 - sL.bt1) * sgn) * isum;
    const float vt2s = (sqL * sL.vt2 + sqR * sR.vt2 + (sR.bt2 - sL.bt2) * sgn) * isum;
    const float bt1s =
        (sqL * sR.bt1 + sqR * sL.bt1 + sqL * sqR * (sR.vt1 - sL.vt1) * sgn) * isum;
    const float bt2s =
        (sqL * sR.bt2 + sqR * sL.bt2 + sqL * sqR * (sR.vt2 - sL.vt2) * sgn) * isum;
    const float vbss = SM * bn + vt1s * bt1s + vt2s * bt2s;
    if (SM >= 0.0f) {
        const float vbs = SM * bn + sL.vt1 * sL.bt1 + sL.vt2 * sL.bt2;
        hlld_star ss = {sL.rs, vt1s, vt2s, bt1s, bt2s,
                        sL.es - sqL * (vbs - vbss) * sgn};
        mhd_phys_flux(L, eL, ptL, &f);
        hlld_add_star(L, eL, SL, SM, &sL, &f);
        // F**L = F*L + S*L (U**L - U*L)
        f.fr += SLs * (ss.rs - sL.rs);
        f.fmn += SLs * (ss.rs * SM - sL.rs * SM);
        f.fmt1 += SLs * (ss.rs * ss.vt1 - sL.rs * sL.vt1);
        f.fmt2 += SLs * (ss.rs * ss.vt2 - sL.rs * sL.vt2);
        f.fe += SLs * (ss.es - sL.es);
        f.fbt1 += SLs * (ss.bt1 - sL.bt1);
        f.fbt2 += SLs * (ss.bt2 - sL.bt2);
    } else {
        const float vbs = SM * bn + sR.vt1 * sR.bt1 + sR.vt2 * sR.bt2;
        hlld_star ss = {sR.rs, vt1s, vt2s, bt1s, bt2s,
                        sR.es + sqR * (vbs - vbss) * sgn};
        mhd_phys_flux(R, eR, ptR, &f);
        hlld_add_star(R, eR, SR, SM, &sR, &f);
        f.fr += SRs * (ss.rs - sR.rs);
        f.fmn += SRs * (ss.rs * SM - sR.rs * SM);
        f.fmt1 += SRs * (ss.rs * ss.vt1 - sR.rs * sR.vt1);
        f.fmt2 += SRs * (ss.rs * ss.vt2 - sR.rs * sR.vt2);
        f.fe += SRs * (ss.es - sR.es);
        f.fbt1 += SRs * (ss.bt1 - sR.bt1);
        f.fbt2 += SRs * (ss.bt2 - sR.bt2);
    }
    return f;
}

// Left-biased WENO5-Z value at the upper face of the centre cell q0, computed
// on values scaled by the stencil's largest magnitude so the weights are
// scale-free and nothing overflows; a constant stencil returns q0 exactly.
// Branch-free (a stencil below FLT_MIN selects q0) so block loops vectorize.
static inline float weno5z_left(float qm2, float qm1, float q0, float qp1,
                                float qp2)
{
    const float sm = fmaxf(fmaxf(fmaxf(fabsf(qm2), fabsf(qm1)),
                                 fmaxf(fabsf(q0), fabsf(qp1))),
                           fabsf(qp2));
    const int ok = sm >= FLT_MIN;
    const float s = ok ? sm : 1.0f;
    const float inv = 1.0f / s;
    const float u0 = q0 * inv;
    const float dm2 = qm2 * inv - u0;
    const float dm1 = qm1 * inv - u0;
    const float dp1 = qp1 * inv - u0;
    const float dp2 = qp2 * inv - u0;
    const float p0 = (2.0f * dm2 - 7.0f * dm1) * (1.0f / 6.0f);
    const float p1 = (2.0f * dp1 - dm1) * (1.0f / 6.0f);
    const float p2 = (5.0f * dp1 - dp2) * (1.0f / 6.0f);
    const float a0 = dm2 - 2.0f * dm1, b0 = dm2 - 4.0f * dm1;
    const float a1 = dm1 + dp1, b1 = dm1 - dp1;
    const float a2 = dp2 - 2.0f * dp1, b2 = dp2 - 4.0f * dp1;
    const float c13 = 13.0f / 12.0f;
    const float be0 = c13 * a0 * a0 + 0.25f * b0 * b0;
    const float be1 = c13 * a1 * a1 + 0.25f * b1 * b1;
    const float be2 = c13 * a2 * a2 + 0.25f * b2 * b2;
    const float tau = fabsf(be0 - be2);
    const float w0 = 0.1f * (1.0f + tau / (be0 + MHD_WENO_EPS));
    const float w1 = 0.6f * (1.0f + tau / (be1 + MHD_WENO_EPS));
    const float w2 = 0.3f * (1.0f + tau / (be2 + MHD_WENO_EPS));
    const float corr = (w0 * p0 + w1 * p1 + w2 * p2) / (w0 + w1 + w2);
    const float res = q0 + corr * s;
    return ok ? res : q0;
}

static inline float limited_slope(float dm, float dp, int method)
{
    const int same = (dm > 0.0f && dp > 0.0f) || (dm < 0.0f && dp < 0.0f);
    float v;
    if (method == BM_MHD_RECON_MUSCL_MINMOD) {
        v = dm > 0.0f ? fminf(dm, dp) : fmaxf(dm, dp);
    } else if (method == BM_MHD_RECON_MUSCL_VANLEER) {
        v = 2.0f * dm * dp / (dm + dp);
    } else {
        const float m = fminf(fminf(2.0f * fabsf(dm), 2.0f * fabsf(dp)),
                              0.5f * fabsf(dm + dp));
        v = dm > 0.0f ? m : -m;
    }
    return same ? v : 0.0f;
}

static inline float muscl_left(float qm1, float q0, float qp1, int method)
{
    const float sm = fmaxf(fmaxf(fabsf(qm1), fabsf(q0)), fabsf(qp1));
    const int ok = sm >= FLT_MIN;
    const float s = ok ? sm : 1.0f;
    const float inv = 1.0f / s;
    const float u0 = q0 * inv;
    const float dm = u0 - qm1 * inv;
    const float dp = qp1 * inv - u0;
    const float res = q0 + (0.5f * limited_slope(dm, dp, method)) * s;
    return ok ? res : q0;
}

// Left (from cell pos-1) and right (from cell pos) states at the face between
// stencil entries q[2] and q[3] of q[0..5] = cells pos-3 .. pos+2.
static inline void recon_pair(const float *q, int method, float *l, float *r)
{
    if (method == BM_MHD_RECON_WENO5Z) {
        *l = weno5z_left(q[0], q[1], q[2], q[3], q[4]);
        *r = weno5z_left(q[5], q[4], q[3], q[2], q[1]);
    } else {
        *l = muscl_left(q[1], q[2], q[3], method);
        *r = muscl_left(q[4], q[3], q[2], method);
    }
}

static inline int32_t map_cell(int32_t i, int32_t n, int bc, int *refl)
{
    *refl = 0;
    if (i >= 0 && i < n) return i;
    if (bc == BM_MHD_BC_PERIODIC) {
        int32_t m = i % n;
        return m < 0 ? m + n : m;
    }
    if (bc == BM_MHD_BC_OUTFLOW) return i < 0 ? 0 : n - 1;
    *refl = 1;
    int32_t m = i < 0 ? (-1 - i) : (2 * n - 1 - i);
    if (m < 0) m = 0;
    if (m >= n) m = n - 1;
    return m;
}

// ---------------------------------------------------------------------------
// 1. Batched Riemann fluxes
// ---------------------------------------------------------------------------

static inline int all_finite(const float *v, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) {
        if (!isfinite(v[i])) return 0;
    }
    return 1;
}

// Conserved (rho, m, E[, B]) to normal-x primitives; returns error bits.
static inline uint32_t cons_to_prim(const float *u, int mhd, float bn, float g,
                                    mhd_prim *s)
{
    s->r = u[0];
    if (!(s->r > 0.0f)) return MHD_ERR_RANGE;
    const float inv = 1.0f / s->r;
    s->vn = u[1] * inv;
    s->vt1 = u[2] * inv;
    s->vt2 = u[3] * inv;
    const float ke = 0.5f * (u[1] * s->vn + u[2] * s->vt1 + u[3] * s->vt2);
    float bm = 0.0f;
    if (mhd) {
        s->bn = bn;
        s->bt1 = u[6];
        s->bt2 = u[7];
        bm = 0.5f * (u[5] * u[5] + u[6] * u[6] + u[7] * u[7]);
    } else {
        s->bn = 0.0f;
        s->bt1 = 0.0f;
        s->bt2 = 0.0f;
    }
    s->p = (g - 1.0f) * (u[4] - ke - bm);
    if (!isfinite(s->vn) || !isfinite(s->vt1) || !isfinite(s->vt2) ||
        !isfinite(s->p) || !(s->p > 0.0f)) {
        return MHD_ERR_RANGE;
    }
    return 0u;
}

__attribute__((visibility("hidden"))) uint32_t
bm_cpu_mhd_riemann_one(const float *ul, const float *ur, float *out,
                       int solver, int ws, float g, float *smax)
{
    const int mhd = solver == BM_MHD_HLLD;
    const uint32_t nv = mhd ? 8u : 5u;
    *smax = 0.0f;
    if (!all_finite(ul, nv) || !all_finite(ur, nv)) return MHD_ERR_NF;
    const float bn = mhd ? 0.5f * ul[5] + 0.5f * ur[5] : 0.0f;
    mhd_prim L, R;
    uint32_t e = cons_to_prim(ul, mhd, bn, g, &L);
    e |= cons_to_prim(ur, mhd, bn, g, &R);
    if (e != 0u) return e;
    const mhd_flux f = mhd ? mhd_hlld(&L, &R, g, ws, smax)
                           : mhd_hllc(&L, &R, g, ws, smax);
    out[0] = f.fr;
    out[1] = f.fmn;
    out[2] = f.fmt1;
    out[3] = f.fmt2;
    out[4] = f.fe;
    if (mhd) {
        out[5] = 0.0f;
        out[6] = f.fbt1;
        out[7] = f.fbt2;
    }
    if (!all_finite(out, nv) || !isfinite(*smax)) return MHD_ERR_RANGE;
    return 0u;
}

typedef struct riemann_job {
    const float *ul, *ur;
    float *flux;
    uint64_t lo, hi;
    uint32_t parts;
    int solver, ws;
    float g;
    uint32_t err;
    float smax[BM_SME_MAX_THREADS];
} riemann_job;

#define MHD_RIEMANN_BLOCK 256u

static inline uint32_t nonfin(float x)
{
    return fabsf(x) < INFINITY ? 0u : 1u;
}

static inline uint32_t nonpos(float x) { return x > 0.0f ? 0u : 1u; }

// HLLC over cnt interfaces with every branch turned into a select, so the
// loop vectorizes: the same arithmetic as mhd_hllc, the supersonic and star
// fluxes picked by mask, and the error bits of cons_to_prim, all_finite and
// the output check kept per interface in ef.
static inline __attribute__((always_inline)) void
hllc_rows(const float *restrict ul, const float *restrict ur,
          float *restrict out, uint32_t cnt, float g, int davis,
          float *restrict sm, uint32_t *restrict ef)
{
    const float gm1 = g - 1.0f;
    const float gm1inv = 1.0f / gm1;
    for (uint32_t i = 0u; i < cnt; i++) {
        const float *a = ul + (size_t)i * 5u;
        const float *b = ur + (size_t)i * 5u;
        const float a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3], a4 = a[4];
        const float b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3], b4 = b[4];
        const uint32_t nf = nonfin(a0) | nonfin(a1) | nonfin(a2) |
                            nonfin(a3) | nonfin(a4) | nonfin(b0) |
                            nonfin(b1) | nonfin(b2) | nonfin(b3) | nonfin(b4);
        const float iL = 1.0f / a0, iR = 1.0f / b0;
        const float vnL = a1 * iL, t1L = a2 * iL, t2L = a3 * iL;
        const float vnR = b1 * iR, t1R = b2 * iR, t2R = b3 * iR;
        const float pL = gm1 * (a4 - 0.5f * (a1 * vnL + a2 * t1L + a3 * t2L) -
                                0.0f);
        const float pR = gm1 * (b4 - 0.5f * (b1 * vnR + b2 * t1R + b3 * t2R) -
                                0.0f);
        // A non-finite velocity leaves the pressure NaN or -inf, so the
        // pressure tests cover the velocity tests of cons_to_prim.
        uint32_t rg = nonpos(a0) | nonpos(b0) | nonfin(pL) | nonpos(pL) |
                      nonfin(pR) | nonpos(pR);
        const float eL =
            pL * gm1inv + 0.5f * a0 * (vnL * vnL + t1L * t1L + t2L * t2L);
        const float eR =
            pR * gm1inv + 0.5f * b0 * (vnR * vnR + t1R * t1R + t2R * t2R);
        const float cL = sqrtf(g * pL / a0);
        const float cR = sqrtf(g * pR / b0);
        float SL, SR;
        if (davis) {
            SL = fminf(vnL - cL, vnR - cR);
            SR = fmaxf(vnL + cL, vnR + cR);
        } else {
            const float sl = sqrtf(a0), sr = sqrtf(b0);
            const float inv = 1.0f / (sl + sr);
            const float un = (sl * vnL + sr * vnR) * inv;
            const float u1 = (sl * t1L + sr * t1R) * inv;
            const float u2 = (sl * t2L + sr * t2R) * inv;
            const float hL = (eL + pL) / a0;
            const float hR = (eR + pR) / b0;
            const float h = (sl * hL + sr * hR) * inv;
            const float c2 = gm1 * (h - 0.5f * (un * un + u1 * u1 + u2 * u2));
            const float c = sqrtf(fmaxf(c2, 0.0f));
            SL = fminf(vnL - cL, un - c);
            SR = fmaxf(vnR + cR, un + c);
        }
        const float smax = fmaxf(fabsf(SL), fabsf(SR));
        const float dL = a0 * (SL - vnL);
        const float dR = b0 * (SR - vnR);
        const float den = dR - dL;
        const float SM = (dR * vnR - dL * vnL - (pR - pL)) / den;
        const float ps = (dR * pL - dL * pR + dL * dR * (vnR - vnL)) / den;
        const uint32_t sup_l = SL >= 0.0f ? 1u : 0u;
        const uint32_t sup_r = (sup_l ^ 1u) & (SR <= 0.0f ? 1u : 0u);
        const uint32_t left = sup_l | ((sup_r ^ 1u) & (SM >= 0.0f ? 1u : 0u));
        const float r = left ? a0 : b0, vn = left ? vnL : vnR;
        const float t1 = left ? t1L : t1R, t2 = left ? t2L : t2R;
        const float pp = left ? pL : pR, e = left ? eL : eR;
        const float S = left ? SL : SR;
        const float m = r * vn;
        float f0 = m, f1 = m * vn + pp, f2 = m * t1, f3 = m * t2;
        float f4 = (e + pp) * vn;
        const float d = r * (S - vn);
        const float rs = d / (S - SM);
        const float es = ((S - vn) * e - pp * vn + ps * SM) / (S - SM);
        const uint32_t star = (sup_l | sup_r) ^ 1u;
        f0 = star ? f0 + S * (rs - r) : f0;
        f1 = star ? f1 + S * (rs * SM - r * vn) : f1;
        f2 = star ? f2 + S * (rs * t1 - r * t1) : f2;
        f3 = star ? f3 + S * (rs * t2 - r * t2) : f3;
        f4 = star ? f4 + S * (es - e) : f4;
        rg |= nonfin(f0) | nonfin(f1) | nonfin(f2) | nonfin(f3) | nonfin(f4) |
              nonfin(smax);
        float *o = out + (size_t)i * 5u;
        o[0] = f0;
        o[1] = f1;
        o[2] = f2;
        o[3] = f3;
        o[4] = f4;
        sm[i] = smax;
        ef[i] = nf ? MHD_ERR_NF : (rg ? MHD_ERR_RANGE : 0u);
    }
}

static void riemann_part(void *ctx, uint32_t p)
{
    riemann_job *j = (riemann_job *)ctx;
    const uint32_t nv = j->solver == BM_MHD_HLLD ? 8u : 5u;
    uint64_t lo, hi;
    part_range(j->hi - j->lo, j->parts, p, &lo, &hi);
    lo += j->lo;
    hi += j->lo;
    uint32_t e = 0u;
    float sm = 0.0f;
    if (j->solver == BM_MHD_HLLC) {
        float smb[MHD_RIEMANN_BLOCK];
        uint32_t eb[MHD_RIEMANN_BLOCK];
        for (uint64_t i = lo; i < hi; i += MHD_RIEMANN_BLOCK) {
            const uint32_t cnt = (uint32_t)(hi - i < MHD_RIEMANN_BLOCK
                                                ? hi - i
                                                : MHD_RIEMANN_BLOCK);
            const float *a = j->ul + i * 5u, *b = j->ur + i * 5u;
            float *o = j->flux + i * 5u;
            if (j->ws == BM_MHD_WAVE_DAVIS) {
                hllc_rows(a, b, o, cnt, j->g, 1, smb, eb);
            } else {
                hllc_rows(a, b, o, cnt, j->g, 0, smb, eb);
            }
            for (uint32_t k = 0u; k < cnt; k++) {
                e |= eb[k];
                sm = fmaxf(sm, eb[k] == 0u ? smb[k] : 0.0f);
            }
        }
        j->smax[p] = sm;
        if (e != 0u) __atomic_fetch_or(&j->err, e, __ATOMIC_RELAXED);
        return;
    }
    for (uint64_t i = lo; i < hi; i++) {
        float s = 0.0f;
        e |= bm_cpu_mhd_riemann_one(j->ul + i * nv, j->ur + i * nv,
                                    j->flux + i * nv, j->solver, j->ws, j->g,
                                    &s);
        sm = fmaxf(sm, s);
    }
    j->smax[p] = sm;
    if (e != 0u) __atomic_fetch_or(&j->err, e, __ATOMIC_RELAXED);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_mhd_riemann_range(const float *ul, const float *ur, float *flux,
                         const bm_mhd_riemann_params *params, uint32_t lo,
                         uint32_t hi, float *smax_out)
{
    riemann_job j;
    memset(&j, 0, sizeof j);
    j.ul = ul;
    j.ur = ur;
    j.flux = flux;
    j.lo = lo;
    j.hi = hi;
    j.solver = params->solver;
    j.ws = params->wave_speed;
    j.g = params->gamma;
    j.parts = choose_threads(params->threads, (hi - lo + 4095u) / 4096u);
    if (j.parts == 1u) {
        riemann_part(&j, 0u);
    } else {
        bm_sme_pool_run(riemann_part, &j, j.parts);
    }
    float sm = 0.0f;
    for (uint32_t p = 0u; p < j.parts; p++) sm = fmaxf(sm, j.smax[p]);
    if (smax_out != NULL) *smax_out = sm;
    return emask_to_status(__atomic_load_n(&j.err, __ATOMIC_RELAXED));
}

bm_status bm_cpu_mhd_riemann_f32(const float *u_left, const float *u_right,
                                 float *flux_out,
                                 const bm_mhd_riemann_params *params,
                                 bm_mhd_info *info)
{
    bm_status st = bm_mhd_riemann_params_check(params);
    if (st != BM_OK) return st;
    if (u_left == NULL || u_right == NULL || flux_out == NULL) {
        return BM_ERR_ARG;
    }
    float sm = 0.0f;
    st = bm_cpu_mhd_riemann_range(u_left, u_right, flux_out, params, 0u,
                                  params->n, &sm);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n;
        info->max_speed = (double)sm;
    }
    return st;
}

// ---------------------------------------------------------------------------
// 2. Interface reconstruction
// ---------------------------------------------------------------------------

#define MHD_RECON_BLOCK 128u

typedef struct recon_job {
    const float *q;
    float *ql, *qr;
    const bm_mhd_reconstruct_params *p;
    uint64_t lo, hi;
    uint32_t parts;
    uint32_t err;
} recon_job;

// s[k][i] is stencil entry k (cells pos-3 .. pos+2) of face i.
static void recon_rows(const float *const s[6], int method, uint32_t cnt,
                       float *restrict l, float *restrict r)
{
    const float *s0 = s[0], *s1 = s[1], *s2 = s[2];
    const float *s3 = s[3], *s4 = s[4], *s5 = s[5];
    switch (method) {
    case BM_MHD_RECON_WENO5Z:
        for (uint32_t i = 0u; i < cnt; i++) {
            l[i] = weno5z_left(s0[i], s1[i], s2[i], s3[i], s4[i]);
            r[i] = weno5z_left(s5[i], s4[i], s3[i], s2[i], s1[i]);
        }
        break;
    case BM_MHD_RECON_MUSCL_MINMOD:
        for (uint32_t i = 0u; i < cnt; i++) {
            l[i] = muscl_left(s1[i], s2[i], s3[i], BM_MHD_RECON_MUSCL_MINMOD);
            r[i] = muscl_left(s4[i], s3[i], s2[i], BM_MHD_RECON_MUSCL_MINMOD);
        }
        break;
    case BM_MHD_RECON_MUSCL_VANLEER:
        for (uint32_t i = 0u; i < cnt; i++) {
            l[i] = muscl_left(s1[i], s2[i], s3[i], BM_MHD_RECON_MUSCL_VANLEER);
            r[i] = muscl_left(s4[i], s3[i], s2[i], BM_MHD_RECON_MUSCL_VANLEER);
        }
        break;
    default:
        for (uint32_t i = 0u; i < cnt; i++) {
            l[i] = muscl_left(s1[i], s2[i], s3[i], BM_MHD_RECON_MUSCL_MC);
            r[i] = muscl_left(s4[i], s3[i], s2[i], BM_MHD_RECON_MUSCL_MC);
        }
        break;
    }
}

static inline uint32_t rows_bad(const float *x, uint32_t n)
{
    uint32_t b = 0u;
    for (uint32_t i = 0u; i < n; i++) b |= !(fabsf(x[i]) <= FLT_MAX);
    return b;
}

// Faces [f0, f0 + cnt) share one x line of the face grid. The stencil cells
// are deinterleaved into one row per variable (sign applied in reflected
// cells), reconstructed branch-free across the block, then interleaved back.
static inline __attribute__((always_inline)) uint32_t
recon_block_nv(const float *q, float *ql, float *qr,
               const bm_mhd_reconstruct_params *p, uint64_t f0, uint32_t cnt,
               const uint32_t nv)
{
    const uint32_t nx = p->nx, ny = p->ny, a = p->axis;
    const uint32_t odd = p->odd_var_mask;
    const uint64_t ex0 = (uint64_t)nx + (a == 0u ? 1u : 0u);
    const uint64_t ex1 = (uint64_t)ny + (a == 1u ? 1u : 0u);
    const uint32_t x0 = (uint32_t)(f0 % ex0);
    const uint64_t line = f0 / ex0;
    const uint32_t y = (uint32_t)(line % ex1);
    const uint32_t z = (uint32_t)(line / ex1);
    float ext[BM_MHD_MAX_VARS][MHD_RECON_BLOCK + 5u];
    float rows[6][BM_MHD_MAX_VARS][MHD_RECON_BLOCK];
    float lo[BM_MHD_MAX_VARS][MHD_RECON_BLOCK];
    float ro[BM_MHD_MAX_VARS][MHD_RECON_BLOCK];
    uint32_t nf = 0u, rg = 0u;
    if (a == 0u) {
        const float *row = q + ((size_t)z * ny + y) * nx * nv;
        const uint32_t ne = cnt + 5u;
        for (uint32_t j = 0u; j < ne; j++) {
            int refl;
            const int32_t c =
                map_cell((int32_t)(x0 + j) - 3, (int32_t)nx, p->bc, &refl);
            const float *src = row + (size_t)c * nv;
            for (uint32_t v = 0u; v < nv; v++) ext[v][j] = src[v];
            if (refl) {
                for (uint32_t v = 0u; v < nv; v++) {
                    if ((odd >> v) & 1u) ext[v][j] = -1.0f * ext[v][j];
                }
            }
        }
        for (uint32_t v = 0u; v < nv; v++) nf |= rows_bad(ext[v], ne);
    } else {
        const uint32_t na = a == 1u ? ny : p->nz;
        const uint32_t pa = a == 1u ? y : z;
        for (int k = 0; k < 6; k++) {
            int refl;
            const size_t m = (size_t)map_cell((int32_t)pa - 3 + k,
                                              (int32_t)na, p->bc, &refl);
            const size_t base = (a == 1u ? ((size_t)z * ny + m) * nx
                                         : (m * ny + y) * nx) +
                                x0;
            const float *src = q + base * nv;
            for (uint32_t i = 0u; i < cnt; i++) {
                for (uint32_t v = 0u; v < nv; v++) {
                    rows[k][v][i] = src[(size_t)i * nv + v];
                }
            }
            for (uint32_t v = 0u; v < nv; v++) {
                nf |= rows_bad(rows[k][v], cnt);
                if (refl && ((odd >> v) & 1u)) {
                    for (uint32_t i = 0u; i < cnt; i++) {
                        rows[k][v][i] = -1.0f * rows[k][v][i];
                    }
                }
            }
        }
    }
    for (uint32_t v = 0u; v < nv; v++) {
        const float *sp[6];
        for (int k = 0; k < 6; k++) {
            sp[k] = a == 0u ? ext[v] + k : rows[k][v];
        }
        recon_rows(sp, p->method, cnt, lo[v], ro[v]);
        rg |= rows_bad(lo[v], cnt) | rows_bad(ro[v], cnt);
    }
    float *dl = ql + f0 * nv;
    float *dr = qr + f0 * nv;
    for (uint32_t i = 0u; i < cnt; i++) {
        for (uint32_t v = 0u; v < nv; v++) {
            dl[(size_t)i * nv + v] = lo[v][i];
            dr[(size_t)i * nv + v] = ro[v][i];
        }
    }
    return (nf != 0u ? MHD_ERR_NF : 0u) | (rg != 0u ? MHD_ERR_RANGE : 0u);
}

static uint32_t recon_block(const float *q, float *ql, float *qr,
                            const bm_mhd_reconstruct_params *p, uint64_t f0,
                            uint32_t cnt)
{
    switch (p->n_var) {
    case 5u: return recon_block_nv(q, ql, qr, p, f0, cnt, 5u);
    case 8u: return recon_block_nv(q, ql, qr, p, f0, cnt, 8u);
    default: return recon_block_nv(q, ql, qr, p, f0, cnt, p->n_var);
    }
}

static void recon_part(void *ctx, uint32_t pi)
{
    recon_job *j = (recon_job *)ctx;
    const bm_mhd_reconstruct_params *p = j->p;
    const uint64_t ex0 = (uint64_t)p->nx + (p->axis == 0u ? 1u : 0u);
    uint64_t lo, hi;
    part_range(j->hi - j->lo, j->parts, pi, &lo, &hi);
    lo += j->lo;
    hi += j->lo;
    uint32_t e = 0u;
    uint64_t f = lo;
    while (f < hi) {
        uint64_t cnt = ex0 - f % ex0;
        if (cnt > hi - f) cnt = hi - f;
        if (cnt > MHD_RECON_BLOCK) cnt = MHD_RECON_BLOCK;
        e |= recon_block(j->q, j->ql, j->qr, p, f, (uint32_t)cnt);
        f += cnt;
    }
    if (e != 0u) __atomic_fetch_or(&j->err, e, __ATOMIC_RELAXED);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_mhd_reconstruct_range(const float *q, float *ql, float *qr,
                             const bm_mhd_reconstruct_params *params,
                             uint64_t lo, uint64_t hi)
{
    recon_job j;
    memset(&j, 0, sizeof j);
    j.q = q;
    j.ql = ql;
    j.qr = qr;
    j.p = params;
    j.lo = lo;
    j.hi = hi;
    j.parts = choose_threads(params->threads, (hi - lo + 2047u) / 2048u);
    if (j.parts == 1u) {
        recon_part(&j, 0u);
    } else {
        bm_sme_pool_run(recon_part, &j, j.parts);
    }
    return emask_to_status(__atomic_load_n(&j.err, __ATOMIC_RELAXED));
}

bm_status bm_cpu_mhd_reconstruct_f32(const float *q, float *q_left,
                                     float *q_right,
                                     const bm_mhd_reconstruct_params *params,
                                     bm_mhd_info *info)
{
    bm_status st = bm_mhd_reconstruct_params_check(params);
    if (st != BM_OK) return st;
    if (q == NULL || q_left == NULL || q_right == NULL) return BM_ERR_ARG;
    const uint64_t nf = bm_mhd_recon_face_count(params);
    st = bm_cpu_mhd_reconstruct_range(q, q_left, q_right, params, 0u, nf);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)nf;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Grid geometry shared by the steppers
// ---------------------------------------------------------------------------

typedef struct mhd_dims {
    uint32_t n[3];
    int bc[3];
    float d[3];
    float inv_d[3];
    size_t ncell;
    size_t nf[3];  // faces per orientation
    size_t foff[3]; // offsets of the orientations inside the face field
    size_t nface;
    size_t ne[3];  // edges along each axis
} mhd_dims;

static void dims_init(mhd_dims *d, const bm_mhd_grid *g)
{
    d->n[0] = g->nx;
    d->n[1] = g->ny;
    d->n[2] = g->nz;
    d->bc[0] = g->bc_x;
    d->bc[1] = g->bc_y;
    d->bc[2] = g->bc_z;
    d->d[0] = g->dx;
    d->d[1] = g->dy;
    d->d[2] = g->dz;
    for (int a = 0; a < 3; a++) d->inv_d[a] = 1.0f / d->d[a];
    const size_t x = g->nx, y = g->ny, z = g->nz;
    d->ncell = x * y * z;
    d->nf[0] = (x + 1u) * y * z;
    d->nf[1] = x * (y + 1u) * z;
    d->nf[2] = x * y * (z + 1u);
    d->foff[0] = 0u;
    d->foff[1] = d->nf[0];
    d->foff[2] = d->nf[0] + d->nf[1];
    d->nface = d->nf[0] + d->nf[1] + d->nf[2];
    d->ne[0] = x * (y + 1u) * (z + 1u);
    d->ne[1] = (x + 1u) * y * (z + 1u);
    d->ne[2] = (x + 1u) * (y + 1u) * z;
}

// Index of the face of orientation a at position c[] (c[a] in [0, n[a]]),
// reading face 0 for the periodic duplicate face n[a].
static inline size_t face_index(const mhd_dims *d, int a, const uint32_t *c)
{
    uint32_t e[3] = {d->n[0], d->n[1], d->n[2]};
    e[a] += 1u;
    uint32_t p[3] = {c[0], c[1], c[2]};
    if (d->bc[a] == BM_MHD_BC_PERIODIC && p[a] == d->n[a]) p[a] = 0u;
    return d->foff[a] + ((size_t)p[2] * e[1] + p[1]) * e[0] + p[0];
}

// Index into a per-orientation flux array (no periodic folding).
static inline size_t flux_index(const mhd_dims *d, int a, const uint32_t *c)
{
    uint32_t e[3] = {d->n[0], d->n[1], d->n[2]};
    e[a] += 1u;
    return ((size_t)c[2] * e[1] + c[1]) * e[0] + c[0];
}

static inline size_t cell_index(const mhd_dims *d, const uint32_t *c)
{
    return ((size_t)c[2] * d->n[1] + c[1]) * d->n[0] + c[0];
}

static inline void edge_extents(const mhd_dims *d, int a, uint32_t *e)
{
    e[0] = d->n[0] + 1u;
    e[1] = d->n[1] + 1u;
    e[2] = d->n[2] + 1u;
    e[a] = d->n[a];
}

static inline size_t edge_index(const mhd_dims *d, int a, const uint32_t *c)
{
    uint32_t e[3];
    edge_extents(d, a, e);
    return ((size_t)c[2] * e[1] + c[1]) * e[0] + c[0];
}

static inline void unflatten(size_t idx, const uint32_t *e, uint32_t *c)
{
    c[0] = (uint32_t)(idx % e[0]);
    c[1] = (uint32_t)((idx / e[0]) % e[1]);
    c[2] = (uint32_t)(idx / ((size_t)e[0] * e[1]));
}

// ---------------------------------------------------------------------------
// Per-cell primitives, validation and wave speeds
// ---------------------------------------------------------------------------

// Cell-centred field of cell c: average of its two faces per axis.
static inline void cell_field(const mhd_dims *d, const float *b,
                              const uint32_t *c, float *bc)
{
    for (int a = 0; a < 3; a++) {
        uint32_t up[3] = {c[0], c[1], c[2]};
        up[a] += 1u;
        bc[a] = 0.5f * b[face_index(d, a, c)] + 0.5f * b[face_index(d, a, up)];
    }
}

// Writes primitives (rho, u, v, w, p[, Bx, By, Bz]) of one cell and returns
// error bits; *speed gets sum_a (|v_a| + c_a) / d_a for valid cells.
static inline uint32_t cell_prim(const mhd_dims *d, const float *u,
                                 const float *b, const uint32_t *c, float g,
                                 int mhd, int input_check, float *w,
                                 float *speed)
{
    const size_t ci = cell_index(d, c);
    const float *s = u + ci * 5u;
    const uint32_t nf_err = input_check ? MHD_ERR_NF : MHD_ERR_RANGE;
    uint32_t e = 0u;
    for (int v = 0; v < 5; v++) {
        if (!isfinite(s[v])) e = nf_err;
    }
    float bc[3] = {0.0f, 0.0f, 0.0f};
    if (mhd) {
        for (int a = 0; a < 3; a++) {
            uint32_t up[3] = {c[0], c[1], c[2]};
            up[a] += 1u;
            if (!isfinite(b[face_index(d, a, c)]) ||
                !isfinite(b[face_index(d, a, up)])) {
                e = nf_err;
            }
        }
        cell_field(d, b, c, bc);
    }
    const float r = s[0];
    const float inv = 1.0f / r;
    const float vx = s[1] * inv, vy = s[2] * inv, vz = s[3] * inv;
    const float ke = 0.5f * (s[1] * vx + s[2] * vy + s[3] * vz);
    const float b2 = bc[0] * bc[0] + bc[1] * bc[1] + bc[2] * bc[2];
    const float p = (g - 1.0f) * (s[4] - ke - 0.5f * b2);
    w[0] = r;
    w[1] = vx;
    w[2] = vy;
    w[3] = vz;
    w[4] = p;
    if (mhd) {
        w[5] = bc[0];
        w[6] = bc[1];
        w[7] = bc[2];
    }
    if (e != 0u) return e;
    if (!(r > 0.0f) || !(p > 0.0f) || !isfinite(p) || !isfinite(vx) ||
        !isfinite(vy) || !isfinite(vz) || !isfinite(b2)) {
        return MHD_ERR_RANGE;
    }
    if (speed != NULL) {
        float sp = 0.0f;
        const float v[3] = {vx, vy, vz};
        for (int a = 0; a < 3; a++) {
            const float ca = mhd ? fast_speed(g, p, r, bc[a], b2)
                                 : sqrtf(g * p / r);
            sp += (fabsf(v[a]) + ca) * d->inv_d[a];
        }
        if (!isfinite(sp)) return MHD_ERR_RANGE;
        *speed = sp;
    }
    return 0u;
}

// ---------------------------------------------------------------------------
// Face fluxes: 5 floats (Euler) or 7 floats (MHD: hydro + E_t1, E_t2)
// ---------------------------------------------------------------------------

static inline int pos_ok(const float *w)
{
    return isfinite(w[0]) && isfinite(w[4]) && w[0] > 0.0f && w[4] > 0.0f;
}

static void face_flux(const mhd_dims *d, int a, const float *W,
                      const float *b, const uint32_t *fc, int mhd, int recon,
                      int ws, float g, float *out)
{
    const int t1 = (a + 1) % 3, t2 = (a + 2) % 3;
    const uint32_t nw = mhd ? 8u : 5u;
    // Primitive slots in rotated order: rho, vn, vt1, vt2, p, bt1, bt2.
    const int slot[7] = {0, 1 + a, 1 + t1, 1 + t2, 4, 5 + t1, 5 + t2};
    const int nrec = mhd ? 7 : 5;
    size_t cell[6];
    int refl[6];
    for (int k = 0; k < 6; k++) {
        uint32_t c[3] = {fc[0], fc[1], fc[2]};
        c[a] = (uint32_t)map_cell((int32_t)fc[a] - 3 + k, (int32_t)d->n[a],
                                  d->bc[a], &refl[k]);
        cell[k] = cell_index(d, c);
    }
    float lw[7], rw[7];
    for (int v = 0; v < nrec; v++) {
        float s[6];
        for (int k = 0; k < 6; k++) {
            const float x = W[cell[k] * nw + (uint32_t)slot[v]];
            s[k] = (refl[k] && v == 1) ? -x : x;
        }
        recon_pair(s, recon, &lw[v], &rw[v]);
    }
    if (!pos_ok(lw)) {
        for (int v = 0; v < nrec; v++) {
            const float x = W[cell[2] * nw + (uint32_t)slot[v]];
            lw[v] = (refl[2] && v == 1) ? -x : x;
        }
    }
    if (!pos_ok(rw)) {
        for (int v = 0; v < nrec; v++) {
            const float x = W[cell[3] * nw + (uint32_t)slot[v]];
            rw[v] = (refl[3] && v == 1) ? -x : x;
        }
    }
    mhd_prim L = {lw[0], lw[1], lw[2], lw[3], lw[4], 0.0f, 0.0f, 0.0f};
    mhd_prim R = {rw[0], rw[1], rw[2], rw[3], rw[4], 0.0f, 0.0f, 0.0f};
    float smax = 0.0f;
    mhd_flux f;
    if (mhd) {
        const float bn = b[face_index(d, a, fc)];
        L.bn = bn;
        R.bn = bn;
        L.bt1 = lw[5];
        L.bt2 = lw[6];
        R.bt1 = rw[5];
        R.bt2 = rw[6];
        f = mhd_hlld(&L, &R, g, ws, &smax);
    } else {
        f = mhd_hllc(&L, &R, g, ws, &smax);
    }
    float m[3];
    m[a] = f.fmn;
    m[t1] = f.fmt1;
    m[t2] = f.fmt2;
    out[0] = f.fr;
    out[1] = m[0];
    out[2] = m[1];
    out[3] = m[2];
    out[4] = f.fe;
    if (mhd) {
        out[5] = f.fbt2;
        out[6] = -f.fbt1;
    }
}

// ---------------------------------------------------------------------------
// Gardiner-Stone upwind constrained-transport edge field E_a
// ---------------------------------------------------------------------------

static inline float upwind(float m, float lo, float hi)
{
    if (m > 0.0f) return lo;
    if (m < 0.0f) return hi;
    return 0.5f * (lo + hi);
}

// Cell-centred E_a = -(v x B)_a from primitives w (8 floats).
static inline float cell_emf(const float *w, int a)
{
    const int b = (a + 1) % 3, c = (a + 2) % 3;
    return w[1 + c] * w[5 + b] - w[1 + b] * w[5 + c];
}

static float edge_emf(const mhd_dims *d, int a, const float *W,
                      const float *const *F, const uint32_t *ec)
{
    const int b = (a + 1) % 3, c = (a + 2) % 3;
    const int32_t Ib = (int32_t)ec[b], Ic = (int32_t)ec[c];
    int r;
    const uint32_t ib0 = (uint32_t)map_cell(Ib - 1, (int32_t)d->n[b], d->bc[b], &r);
    const uint32_t ib1 = (uint32_t)map_cell(Ib, (int32_t)d->n[b], d->bc[b], &r);
    const uint32_t ic0 = (uint32_t)map_cell(Ic - 1, (int32_t)d->n[c], d->bc[c], &r);
    const uint32_t ic1 = (uint32_t)map_cell(Ic, (int32_t)d->n[c], d->bc[c], &r);
    uint32_t p[3];
    p[a] = ec[a];
    // b-faces at b-index Ib in c-cells ic0, ic1 (component E_t2 = E_a).
    p[b] = (uint32_t)Ib;
    p[c] = ic0;
    const float *fb0 = F[b] + flux_index(d, b, p) * 7u;
    p[c] = ic1;
    const float *fb1 = F[b] + flux_index(d, b, p) * 7u;
    // c-faces at c-index Ic in b-cells ib0, ib1 (component E_t1 = E_a).
    p[c] = (uint32_t)Ic;
    p[b] = ib0;
    const float *fc0 = F[c] + flux_index(d, c, p) * 7u;
    p[b] = ib1;
    const float *fc1 = F[c] + flux_index(d, c, p) * 7u;
    // Cell centres (ib, ic).
    p[b] = ib0;
    p[c] = ic0;
    const float e00 = cell_emf(W + cell_index(d, p) * 8u, a);
    p[b] = ib1;
    const float e10 = cell_emf(W + cell_index(d, p) * 8u, a);
    p[b] = ib0;
    p[c] = ic1;
    const float e01 = cell_emf(W + cell_index(d, p) * 8u, a);
    p[b] = ib1;
    const float e11 = cell_emf(W + cell_index(d, p) * 8u, a);
    const float Eb0 = fb0[6], Eb1 = fb1[6];
    const float Ec0 = fc0[5], Ec1 = fc1[5];
    const float A1 = upwind(fb1[0], e01 - Ec0, e11 - Ec1);
    const float A2 = upwind(fb0[0], Ec0 - e00, Ec1 - e10);
    const float B1 = upwind(fc1[0], e10 - Eb0, e11 - Eb1);
    const float B2 = upwind(fc0[0], Eb0 - e00, Eb1 - e01);
    return 0.25f * (Eb1 + Eb0 + Ec1 + Ec0) + 0.25f * (A1 - A2) +
           0.25f * (B1 - B2);
}

// ---------------------------------------------------------------------------
// CPU scratch cache (avoids large mmap/munmap churn across calls)
// ---------------------------------------------------------------------------

static pthread_mutex_t g_mhd_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static void *g_mhd_scratch_ptr[MHD_SCRATCH_SLOTS];
static size_t g_mhd_scratch_len[MHD_SCRATCH_SLOTS];

static void *scratch_take(size_t bytes)
{
    pthread_mutex_lock(&g_mhd_scratch_lock);
    int best = -1;
    for (int i = 0; i < MHD_SCRATCH_SLOTS; i++) {
        if (g_mhd_scratch_ptr[i] != NULL && g_mhd_scratch_len[i] >= bytes &&
            (best < 0 || g_mhd_scratch_len[i] < g_mhd_scratch_len[best])) {
            best = i;
        }
    }
    void *ptr = NULL;
    if (best >= 0) {
        ptr = g_mhd_scratch_ptr[best];
        g_mhd_scratch_ptr[best] = NULL;
        g_mhd_scratch_len[best] = 0u;
    }
    pthread_mutex_unlock(&g_mhd_scratch_lock);
    if (ptr != NULL) return ptr;
    if (posix_memalign(&ptr, 128u, bytes > 128u ? bytes : 128u) != 0) {
        return NULL;
    }
    return ptr;
}

static void scratch_give(void *ptr, size_t bytes)
{
    if (ptr == NULL) return;
    pthread_mutex_lock(&g_mhd_scratch_lock);
    int slot = -1;
    for (int i = 0; i < MHD_SCRATCH_SLOTS; i++) {
        if (g_mhd_scratch_ptr[i] == NULL) {
            slot = i;
            break;
        }
    }
    if (slot < 0) {
        int small = 0;
        for (int i = 1; i < MHD_SCRATCH_SLOTS; i++) {
            if (g_mhd_scratch_len[i] < g_mhd_scratch_len[small]) small = i;
        }
        if (g_mhd_scratch_len[small] < bytes) {
            free(g_mhd_scratch_ptr[small]);
            slot = small;
        }
    }
    if (slot >= 0) {
        g_mhd_scratch_ptr[slot] = ptr;
        g_mhd_scratch_len[slot] = bytes;
        ptr = NULL;
    }
    pthread_mutex_unlock(&g_mhd_scratch_lock);
    free(ptr);
}

__attribute__((destructor)) static void scratch_release_all(void)
{
    pthread_mutex_lock(&g_mhd_scratch_lock);
    for (int i = 0; i < MHD_SCRATCH_SLOTS; i++) {
        free(g_mhd_scratch_ptr[i]);
        g_mhd_scratch_ptr[i] = NULL;
        g_mhd_scratch_len[i] = 0u;
    }
    pthread_mutex_unlock(&g_mhd_scratch_lock);
}

// ---------------------------------------------------------------------------
// 3. and 4. SSPRK3 steppers
// ---------------------------------------------------------------------------

enum {
    PASS_PRIM = 0,
    PASS_FLUX = 1,
    PASS_EMF = 2,
    PASS_FACE = 3,
    PASS_CELL = 4
};

typedef struct step_job {
    const mhd_dims *d;
    int mhd, recon, ws;
    float g;
    int pass, axis;
    // Stage data: src is the stage state, base the step's starting state.
    const float *u_src, *b_src, *u_base, *b_base;
    float *u_dst, *b_dst;
    float a0, a1, dt;
    int first, check_out, want_speed, input_check;
    float *W;
    float *F[3];
    float *E[3];
    uint32_t parts;
    uint32_t err;
    float smax[BM_SME_MAX_THREADS];
} step_job;

static uint64_t pass_items(const step_job *j)
{
    const mhd_dims *d = j->d;
    switch (j->pass) {
    case PASS_PRIM:
    case PASS_CELL:
        return d->ncell;
    case PASS_FLUX:
        return d->nf[j->axis];
    case PASS_EMF:
        return d->ne[j->axis];
    default:
        return d->nface;
    }
}

static uint32_t run_prim(step_job *j, uint64_t lo, uint64_t hi, float *smax)
{
    const mhd_dims *d = j->d;
    const uint32_t nw = j->mhd ? 8u : 5u;
    uint32_t e = 0u;
    float sm = 0.0f;
    for (uint64_t i = lo; i < hi; i++) {
        uint32_t c[3];
        unflatten(i, d->n, c);
        float sp = 0.0f;
        const uint32_t ce =
            cell_prim(d, j->u_src, j->b_src, c, j->g, j->mhd, j->input_check,
                      j->W + i * nw, j->want_speed ? &sp : NULL);
        e |= ce;
        if (ce == 0u) sm = fmaxf(sm, sp);
    }
    *smax = sm;
    return e;
}

static void run_flux(step_job *j, uint64_t lo, uint64_t hi)
{
    const mhd_dims *d = j->d;
    const int a = j->axis;
    uint32_t e[3] = {d->n[0], d->n[1], d->n[2]};
    e[a] += 1u;
    const uint32_t nfv = j->mhd ? 7u : 5u;
    for (uint64_t i = lo; i < hi; i++) {
        uint32_t c[3];
        unflatten(i, e, c);
        face_flux(d, a, j->W, j->b_src, c, j->mhd, j->recon, j->ws, j->g,
                  j->F[a] + i * nfv);
    }
}

static void run_emf(step_job *j, uint64_t lo, uint64_t hi)
{
    const mhd_dims *d = j->d;
    const int a = j->axis;
    uint32_t e[3];
    edge_extents(d, a, e);
    const float *const F[3] = {j->F[0], j->F[1], j->F[2]};
    for (uint64_t i = lo; i < hi; i++) {
        uint32_t c[3];
        unflatten(i, e, c);
        j->E[a][i] = edge_emf(d, a, j->W, F, c);
    }
}

// dB_a/dt = -(dE_c/db - dE_b/dc) on the a-face at c[], (b, c) cyclic after a.
static inline float face_rhs(const step_job *j, int a, const uint32_t *fc)
{
    const mhd_dims *d = j->d;
    const int b = (a + 1) % 3, c = (a + 2) % 3;
    uint32_t p[3] = {fc[0], fc[1], fc[2]};
    const float ec0 = j->E[c][edge_index(d, c, p)];
    p[b] += 1u;
    const float ec1 = j->E[c][edge_index(d, c, p)];
    p[b] -= 1u;
    const float eb0 = j->E[b][edge_index(d, b, p)];
    p[c] += 1u;
    const float eb1 = j->E[b][edge_index(d, b, p)];
    return -((ec1 - ec0) * d->inv_d[b] - (eb1 - eb0) * d->inv_d[c]);
}

static uint32_t run_face(step_job *j, uint64_t lo, uint64_t hi)
{
    const mhd_dims *d = j->d;
    uint32_t err = 0u;
    for (uint64_t i = lo; i < hi; i++) {
        const int a = i < d->foff[1] ? 0 : (i < d->foff[2] ? 1 : 2);
        uint32_t e[3] = {d->n[0], d->n[1], d->n[2]};
        e[a] += 1u;
        uint32_t c[3];
        unflatten(i - d->foff[a], e, c);
        const int per = d->bc[a] == BM_MHD_BC_PERIODIC;
        // The periodic upper face is written together with face 0, so an
        // in-place call never reads a face another thread already updated.
        if (per && c[a] == d->n[a]) continue;
        const float bn = j->b_src[i] + j->dt * face_rhs(j, a, c);
        const float out = j->first ? bn : j->a0 * j->b_base[i] + j->a1 * bn;
        j->b_dst[i] = out;
        if (per && c[a] == 0u) {
            uint32_t up[3] = {c[0], c[1], c[2]};
            up[a] = d->n[a];
            j->b_dst[d->foff[a] + flux_index(d, a, up)] = out;
        }
        if (j->check_out && !isfinite(out)) err |= MHD_ERR_RANGE;
    }
    return err;
}

static uint32_t run_cell(step_job *j, uint64_t lo, uint64_t hi)
{
    const mhd_dims *d = j->d;
    const uint32_t nfv = j->mhd ? 7u : 5u;
    uint32_t err = 0u;
    for (uint64_t i = lo; i < hi; i++) {
        uint32_t c[3];
        unflatten(i, d->n, c);
        size_t lo_i[3], hi_i[3];
        for (int a = 0; a < 3; a++) {
            uint32_t up[3] = {c[0], c[1], c[2]};
            up[a] += 1u;
            lo_i[a] = flux_index(d, a, c) * nfv;
            hi_i[a] = flux_index(d, a, up) * nfv;
        }
        const float *s = j->u_src + i * 5u;
        float *o = j->u_dst + i * 5u;
        for (int v = 0; v < 5; v++) {
            const float div =
                (j->F[0][hi_i[0] + (uint32_t)v] - j->F[0][lo_i[0] + (uint32_t)v]) *
                    d->inv_d[0] +
                (j->F[1][hi_i[1] + (uint32_t)v] - j->F[1][lo_i[1] + (uint32_t)v]) *
                    d->inv_d[1] +
                (j->F[2][hi_i[2] + (uint32_t)v] - j->F[2][lo_i[2] + (uint32_t)v]) *
                    d->inv_d[2];
            const float un = s[v] - j->dt * div;
            o[v] = j->first ? un : j->a0 * j->u_base[i * 5u + (uint32_t)v] +
                                       j->a1 * un;
        }
        if (j->check_out) {
            float w[8];
            err |= cell_prim(d, j->u_dst, j->b_dst, c, j->g, j->mhd, 0, w,
                             NULL);
        }
    }
    return err;
}

static void step_part(void *ctx, uint32_t p)
{
    step_job *j = (step_job *)ctx;
    uint64_t lo, hi;
    part_range(pass_items(j), j->parts, p, &lo, &hi);
    uint32_t e = 0u;
    switch (j->pass) {
    case PASS_PRIM: {
        float sm = 0.0f;
        e = run_prim(j, lo, hi, &sm);
        j->smax[p] = sm;
        break;
    }
    case PASS_FLUX:
        run_flux(j, lo, hi);
        break;
    case PASS_EMF:
        run_emf(j, lo, hi);
        break;
    case PASS_FACE:
        e = run_face(j, lo, hi);
        break;
    default:
        e = run_cell(j, lo, hi);
        break;
    }
    if (e != 0u) __atomic_fetch_or(&j->err, e, __ATOMIC_RELAXED);
}

static void run_pass(step_job *j, int pass, int axis)
{
    j->pass = pass;
    j->axis = axis;
    const uint64_t items = pass_items(j);
    uint32_t parts = j->parts;
    if (items < (uint64_t)parts * 64u) parts = choose_threads(1u, items);
    const uint32_t keep = j->parts;
    j->parts = parts;
    for (uint32_t p = 0u; p < BM_SME_MAX_THREADS; p++) j->smax[p] = 0.0f;
    if (parts == 1u) {
        step_part(j, 0u);
    } else {
        bm_sme_pool_run(step_part, j, parts);
    }
    j->parts = keep;
}

typedef struct step_out {
    uint32_t steps;
    float t, dt_last;
} step_out;

// Advances one grid by params->n_steps SSPRK3 steps and returns the error
// bits of the first pass that found a problem (0 when every step finished).
// Flux and edge passes raise nothing: a non-finite value they produce reaches
// the next state check, so the result does not depend on pass order.
static uint32_t step_grid(const mhd_dims *d, const bm_mhd_step_params *prm,
                           int mhd, const float *u_in, const float *b_in,
                           float *u_out, float *b_out, float *ws,
                           step_out *res)
{
    const size_t nc = d->ncell;
    const uint32_t nw = mhd ? 8u : 5u, nfv = mhd ? 7u : 5u;
    step_job j;
    memset(&j, 0, sizeof j);
    j.d = d;
    j.mhd = mhd;
    j.recon = prm->recon;
    j.ws = prm->wave_speed;
    j.g = prm->gamma;
    j.parts = choose_threads(prm->threads, nc);
    float *cur = ws;
    j.W = cur;
    cur += nc * nw;
    for (int a = 0; a < 3; a++) {
        j.F[a] = cur;
        cur += d->nf[a] * nfv;
    }
    float *u1 = cur;
    cur += nc * 5u;
    float *u2 = cur;
    cur += nc * 5u;
    float *b1 = NULL, *b2 = NULL;
    if (mhd) {
        for (int a = 0; a < 3; a++) {
            j.E[a] = cur;
            cur += d->ne[a];
        }
        b1 = cur;
        cur += d->nface;
        b2 = cur;
        cur += d->nface;
    }
    const float cfl = prm->cfl > 0.0f ? prm->cfl : BM_MHD_DEFAULT_CFL;
    const float a0s[3] = {0.0f, 0.75f, 1.0f / 3.0f};
    const float a1s[3] = {1.0f, 0.25f, 2.0f / 3.0f};
    const float *ub = u_in, *bb = b_in;
    res->steps = 0u;
    res->t = 0.0f;
    res->dt_last = 0.0f;
    for (uint32_t step = 0u; step < prm->n_steps; step++) {
        float dt = prm->dt;
        for (int s = 0; s < 3; s++) {
            const float *us = s == 0 ? ub : (s == 1 ? u1 : u2);
            const float *bs = s == 0 ? bb : (s == 1 ? b1 : b2);
            float *ud = s == 0 ? u1 : (s == 1 ? u2 : u_out);
            float *bd = s == 0 ? b1 : (s == 1 ? b2 : b_out);
            j.u_src = us;
            j.b_src = bs;
            j.u_base = ub;
            j.b_base = bb;
            j.u_dst = ud;
            j.b_dst = bd;
            j.want_speed = (s == 0 && prm->dt == 0.0f);
            j.input_check = (step == 0u && s == 0);
            run_pass(&j, PASS_PRIM, 0);
            uint32_t e = __atomic_load_n(&j.err, __ATOMIC_RELAXED);
            if (e != 0u) return e;
            if (s == 0) {
                if (prm->dt == 0.0f) {
                    float sm = 0.0f;
                    for (uint32_t p = 0u; p < j.parts; p++) {
                        sm = fmaxf(sm, j.smax[p]);
                    }
                    dt = cfl / sm;
                }
                if (!isfinite(dt) || !(dt > 0.0f) || !isfinite(res->t + dt)) {
                    return MHD_ERR_RANGE;
                }
            }
            j.dt = dt;
            j.a0 = a0s[s];
            j.a1 = a1s[s];
            j.first = s == 0;
            j.check_out = (s == 2 && step + 1u == prm->n_steps);
            for (int a = 0; a < 3; a++) run_pass(&j, PASS_FLUX, a);
            if (mhd) {
                for (int a = 0; a < 3; a++) run_pass(&j, PASS_EMF, a);
                run_pass(&j, PASS_FACE, 0);
            }
            run_pass(&j, PASS_CELL, 0);
            e = __atomic_load_n(&j.err, __ATOMIC_RELAXED);
            if (e != 0u) return e;
        }
        ub = u_out;
        bb = b_out;
        res->steps = step + 1u;
        res->t += dt;
        res->dt_last = dt;
    }
    return 0u;
}

static size_t step_scratch_floats(const mhd_dims *d, int mhd)
{
    const size_t nc = d->ncell;
    const size_t nw = mhd ? 8u : 5u, nfv = mhd ? 7u : 5u;
    size_t n = nc * nw + (d->nf[0] + d->nf[1] + d->nf[2]) * nfv + 2u * nc * 5u;
    if (mhd) n += d->ne[0] + d->ne[1] + d->ne[2] + 2u * d->nface;
    return n;
}

// Normalised divergence max|div B| h / max|B| of one grid. Each cell scales
// its six faces by their largest magnitude first, so no intermediate can
// overflow; cells whose faces are all below MHD_DIV_TINY count as zero.
static double div_b_grid(const mhd_dims *d, const float *b, double *abs_out)
{
    const float h = fminf(fminf(d->d[0], d->d[1]), d->d[2]);
    float mmax = 0.0f, vmax = 0.0f;
    double amax = 0.0;
    for (size_t i = 0u; i < d->ncell; i++) {
        uint32_t c[3];
        unflatten(i, d->n, c);
        float lo[3], hi[3];
        float m = 0.0f;
        for (int a = 0; a < 3; a++) {
            uint32_t up[3] = {c[0], c[1], c[2]};
            up[a] += 1u;
            lo[a] = b[face_index(d, a, c)];
            hi[a] = b[face_index(d, a, up)];
            m = fmaxf(m, fmaxf(fabsf(lo[a]), fabsf(hi[a])));
        }
        mmax = fmaxf(mmax, m);
        double da = 0.0;
        for (int a = 0; a < 3; a++) {
            da += ((double)hi[a] - (double)lo[a]) / (double)d->d[a];
        }
        amax = fmax(amax, fabs(da));
        if (!(m >= MHD_DIV_TINY)) continue;
        const float inv = 1.0f / m;
        float sd = 0.0f;
        for (int a = 0; a < 3; a++) {
            sd += (hi[a] * inv - lo[a] * inv) * (h * d->inv_d[a]);
        }
        vmax = fmaxf(vmax, fabsf(sd) * (m * 0.125f));
    }
    if (abs_out != NULL) *abs_out = amax;
    return mmax > 0.0f ? 8.0 * ((double)vmax / (double)mmax) : 0.0;
}

bm_status bm_mhd_div_b_f32(const float *b_face, const bm_mhd_grid *grid,
                           double *div_norm_out, double *div_abs_out)
{
    if (b_face == NULL || grid == NULL || div_norm_out == NULL) {
        return BM_ERR_ARG;
    }
    if (!bc_ok(grid->bc_x) || !bc_ok(grid->bc_y) || !bc_ok(grid->bc_z)) {
        return BM_ERR_ARG;
    }
    if (!isfinite(grid->dx) || !isfinite(grid->dy) || !isfinite(grid->dz)) {
        return BM_ERR_NONFINITE;
    }
    if (!dims_ok(grid->nx, grid->ny, grid->nz) ||
        bm_mhd_face_count(grid->nx, grid->ny, grid->nz) == 0u ||
        !(grid->dx > 0.0f) || !(grid->dy > 0.0f) || !(grid->dz > 0.0f) ||
        !(1.0f / grid->dx < FLT_MAX) || !(1.0f / grid->dy < FLT_MAX) ||
        !(1.0f / grid->dz < FLT_MAX)) {
        return BM_ERR_RANGE;
    }
    mhd_dims d;
    dims_init(&d, grid);
    for (size_t i = 0u; i < d.nface; i++) {
        if (!isfinite(b_face[i])) return BM_ERR_NONFINITE;
    }
    *div_norm_out = div_b_grid(&d, b_face, div_abs_out);
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_mhd_steps_range(const float *u_in, const float *b_in, float *u_out,
                       float *b_out, const bm_mhd_step_params *params,
                       int mhd, uint32_t g_lo, uint32_t g_hi, int want_div,
                       double *t_out, double *dt_out, double *div_out)
{
    mhd_dims d;
    dims_init(&d, &params->grid);
    const size_t floats = step_scratch_floats(&d, mhd);
    const size_t bytes = floats * sizeof(float);
    float *ws = (float *)scratch_take(bytes);
    if (ws == NULL) return BM_ERR_MEMORY;
    uint32_t emask = 0u;
    step_out first = {0u, 0.0f, 0.0f};
    double div = 0.0;
    // Every member runs to its own end, so an out-of-range member never
    // hides a non-finite one later in the batch.
    for (uint32_t g = g_lo; g < g_hi; g++) {
        step_out r = {0u, 0.0f, 0.0f};
        const size_t uo = (size_t)g * d.ncell * 5u;
        const size_t bo = (size_t)g * d.nface;
        const uint32_t e =
            step_grid(&d, params, mhd, u_in + uo, mhd ? b_in + bo : NULL,
                      u_out + uo, mhd ? b_out + bo : NULL, ws, &r);
        emask |= e;
        if (g == g_lo) first = r;
        if (e == 0u && mhd && want_div) {
            div = fmax(div, div_b_grid(&d, b_out + bo, NULL));
        }
    }
    scratch_give(ws, bytes);
    if (t_out != NULL) *t_out = (double)first.t;
    if (dt_out != NULL) *dt_out = (double)first.dt_last;
    if (div_out != NULL) *div_out = div;
    return emask_to_status(emask);
}

static bm_status run_steps(const float *u_in, const float *b_in, float *u_out,
                           float *b_out, const bm_mhd_step_params *params,
                           int mhd, bm_mhd_info *info)
{
    double t = 0.0, dt = 0.0, div = 0.0;
    const bm_status st = bm_cpu_mhd_steps_range(
        u_in, b_in, u_out, b_out, params, mhd, 0u, params->grid.n_batch,
        info != NULL, &t, &dt, &div);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->grid.n_batch;
        info->steps = params->n_steps;
        info->t_elapsed = t;
        info->dt_last = dt;
        info->div_b = div;
    }
    return st;
}

bm_status bm_cpu_mhd_euler_step_f32(const float *u_in, float *u_out,
                                    const bm_mhd_step_params *params,
                                    bm_mhd_info *info)
{
    bm_status st = bm_mhd_step_params_check(params, 0);
    if (st != BM_OK) return st;
    if (u_in == NULL || u_out == NULL) return BM_ERR_ARG;
    return run_steps(u_in, NULL, u_out, NULL, params, 0, info);
}

bm_status bm_cpu_mhd_step_f32(const float *u_in, const float *b_in,
                              float *u_out, float *b_out,
                              const bm_mhd_step_params *params,
                              bm_mhd_info *info)
{
    bm_status st = bm_mhd_step_params_check(params, 1);
    if (st != BM_OK) return st;
    if (u_in == NULL || b_in == NULL || u_out == NULL || b_out == NULL) {
        return BM_ERR_ARG;
    }
    return run_steps(u_in, b_in, u_out, b_out, params, 1, info);
}
