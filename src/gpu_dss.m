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
#include <sys/sysctl.h>

#include <baremetal/dss.h>
#include <baremetal/timing.h>

// Hidden CPU workers and symbolic tables from src/cpu_dss.c.
__attribute__((visibility("hidden"))) const uint32_t *
bm_dss_sym_table(const bm_dss_symbolic *s, uint32_t id, uint64_t *count);
__attribute__((visibility("hidden"))) void
bm_dss_sym_sizes(const bm_dss_symbolic *s, uint64_t out[12]);
__attribute__((visibility("hidden"))) bm_status
bm_dss_cpu_factor_range(const bm_dss_symbolic *S, uint32_t kind,
                        const bm_dss_factor_desc *desc, uint32_t b0,
                        uint32_t b1, const float *values, float *factor,
                        int32_t *piv, uint32_t threads, uint32_t *mstat);
__attribute__((visibility("hidden"))) bm_status
bm_dss_cpu_factor_subtrees(const bm_dss_symbolic *S, uint32_t kind,
                           const bm_dss_factor_desc *desc, const uint8_t *mask,
                           const float *values, float *factor, float *upd,
                           uint32_t *lpiv, uint32_t threads, uint32_t *mstat);
__attribute__((visibility("hidden"))) void
bm_dss_cpu_factor_stats(const bm_dss_symbolic *S, uint32_t kind, uint32_t batch,
                        const float *factor, const int32_t *piv,
                        float *det_out, uint32_t *inertia_out,
                        bm_dss_info *info);
__attribute__((visibility("hidden"))) bm_status
bm_dss_cpu_solve_range(const bm_dss_symbolic *S, uint32_t kind, uint32_t op,
                       uint32_t flags, uint32_t refine, uint32_t batch,
                       uint32_t nrhs, const float *factor, const int32_t *piv,
                       const float *values, const float *b, float *x,
                       uint32_t threads, double stats[3]);
__attribute__((visibility("hidden"))) uint32_t
bm_dss_trsv_internal_op(uint32_t kind, uint32_t op);

// Layout of the symbolic tables (src/cpu_dss.c).
enum {
    SNI_C0 = 0,
    SNI_NS = 1,
    SNI_NF = 2,
    SNI_ROWS = 3,
    SNI_LX = 4,
    SNI_UOFF = 5,
    SNI_CHILD = 6,
    SNI_NCHILD = 7,
    SNI_RELMAP = 8,
    SNI_ASM = 9,
    SNI_NASM = 10,
    SNI_PARENT = 11,
    SNI_LEVEL = 12,
    SNI_PAN = 13,
    SNI_NPAN = 14,
    SNI_UVEC = 15,
    SNI_FIELDS = 16
};

enum {
    DSS_T_SNI = 0,
    DSS_T_ROWS = 1,
    DSS_T_CHILD = 2,
    DSS_T_RELMAP = 3,
    DSS_T_ASM_SRC = 4,
    DSS_T_ASM_DST = 5,
    DSS_T_LVL_PTR = 6,
    DSS_T_LVL_SN = 7,
    DSS_T_PAN = 8,
    DSS_T_PERM = 9,
    DSS_T_IPERM = 10,
    DSS_T_FPTR = 11,
    DSS_T_FCOL = 12,
    DSS_T_FVAL = 13
};

// bm_dss_sym_sizes slots.
enum {
    SZ_UID = 0,
    SZ_KIND = 1,
    SZ_N = 2,
    SZ_NSN = 3,
    SZ_NLEV = 4,
    SZ_MAXF = 5,
    SZ_FF = 6,
    SZ_UPD = 7,
    SZ_UVF = 8,
    SZ_NNZ = 9,
    SZ_PIV = 10,
    SZ_NFULL = 11
};

enum { DSS_OP_SOLVE = 0, DSS_OP_L = 1, DSS_OP_LT = 2, DSS_OP_U = 3 };

#define DSS_NONE 0xffffffffu
#define DSS_PIV_TWO 0x80000000u
#define DSS_ST_RANGE 1u
#define DSS_ST_NONFINITE 2u
#define DSS_MAX_RAM_BYTES ((uint64_t)6u << 30)
#define DSS_GPU_MAX_NS 8192u
#define DSS_TG 256u
#define DSS_UPD_TG 128u
#define DSS_SOLVE_KC 8u
#define DSS_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define DSS_HETERO_CAL_CALLS 3u
#define DSS_HETERO_RATE_WEIGHT 0.50
#define DSS_HETERO_SNAP_RATIO 1.15
#define DSS_HETERO_OH_CAP_NS 150000ull
#define DSS_HETERO_HYSTERESIS 0.015
#define DSS_HETERO_MIN_FRAC 0.08
#define DSS_HETERO_MAX_FRAC 0.96
#define DSS_AUTO_GPU_FLOPS 2.0e7
#define DSS_AUTO_HETERO_FLOPS 5.0e7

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

typedef struct dss_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} dss_mtl_range;

static inline int mtl_ranges_overlap(dss_mtl_range a, dss_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u || a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const dss_mtl_range *outs, size_t n_outs,
                              const dss_mtl_range *ins, size_t n_ins)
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

static uint64_t gcd_u64(uint64_t a, uint64_t b)
{
    while (b != 0ull) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

// Items per split step so that every split lands on a 128-byte boundary.
static uint64_t cacheline_step_u64(uint64_t item_bytes)
{
    const uint64_t r = item_bytes & 127ull;
    if (r == 0ull) return 1ull;
    return 128ull / gcd_u64(r, 128ull);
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

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline bm_status flags_status(uint32_t f)
{
    if ((f & DSS_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & DSS_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline bm_status summary_status(float code)
{
    if (code == 1.0f) return BM_ERR_NONFINITE;
    if (code == 2.0f) return BM_ERR_RANGE;
    return BM_OK;
}

// Host mirrors of the MSL parameter blocks.
typedef struct dss_fp {
    uint32_t nnz;
    uint32_t factor_floats;
    uint32_t upd_floats;
    uint32_t n;
    uint32_t kind;
    uint32_t q;
    float shift;
    float tau;
    uint32_t flags;
    uint32_t item_off;
    uint32_t piv_stride;
    uint32_t batch;
    uint32_t outs;
} dss_fp;

typedef struct dss_sp {
    uint32_t n;
    uint32_t K;
    uint32_t factor_floats;
    uint32_t uvf;
    uint32_t piv_stride;
    uint32_t kind;
    uint32_t op;
    uint32_t udiag;
    uint32_t item_off;
    uint32_t kc;
    uint32_t nnz;
    uint32_t full;
} dss_sp;

_Static_assert(sizeof(dss_fp) == 52u, "FP layout");
_Static_assert(sizeof(dss_sp) == 48u, "SP layout");

// ---------------------------------------------------------------------------
// Runtime-compiled MSL (MTLMathModeSafe)
// ---------------------------------------------------------------------------

static NSString *dss_msl_part1(void)
{
    return @
    "#include <metal_stdlib>\n"
    "#include <metal_simdgroup_matrix>\n"
    "using namespace metal;\n"
    "\n"
    "struct Sni {\n"
    "    uint c0, ns, nf, rows, lx, uoff, child, nchild;\n"
    "    uint relmap, asmp, nasm, parent, level, pan, npan, uvec;\n"
    "};\n"
    "\n"
    "struct FP {\n"
    "    uint nnz;\n"
    "    uint factor_floats;\n"
    "    uint upd_floats;\n"
    "    uint n;\n"
    "    uint kind;\n"
    "    uint q;\n"
    "    float shift;\n"
    "    float tau;\n"
    "    uint flags;\n"
    "    uint item_off;\n"
    "    uint piv_stride;\n"
    "    uint batch;\n"
    "    uint outs;     // bit0 piv, bit1 det, bit2 inertia\n"
    "};\n"
    "\n"
    "#define ST_RANGE 1u\n"
    "#define ST_NONFIN 2u\n"
    "#define PIV_TWO 0x80000000u\n"
    "#define TG 256u\n"
    "\n"
    "static inline void flag_or(device atomic_uint *st, uint b, uint f)\n"
    "{\n"
    "    atomic_fetch_or_explicit(&st[b], f, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "kernel void dss_zero(device float *fac [[buffer(0)]],\n"
    "                     device float *upd [[buffer(1)]],\n"
    "                     device const uint *items [[buffer(2)]],\n"
    "                     device const Sni *sni [[buffer(3)]],\n"
    "                     constant FP &P [[buffer(4)]],\n"
    "                     uint2 tg [[threadgroup_position_in_grid]],\n"
    "                     uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    device const uint *I = items + P.item_off + tg.x * 4u;\n"
    "    const Sni S = sni[I[0]];\n"
    "    const uint b = tg.y;\n"
    "    const uint e = I[2] + I[3];\n"
    "    if (I[1] == 0u) {\n"
    "        device float *F = fac + (ulong)b * P.factor_floats + S.lx;\n"
    "        for (uint f = I[2] + tid; f < e; f += TG) {\n"
    "            const uint col = f / S.nf;\n"
    "            const uint row = f - col * S.nf;\n"
    "            F[f] = (col < S.ns && row == col) ? P.shift : 0.0f;\n"
    "        }\n"
    "    } else {\n"
    "        device float *C = upd + (ulong)b * P.upd_floats + S.uoff;\n"
    "        for (uint f = I[2] + tid; f < e; f += TG) C[f] = 0.0f;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void dss_scatter(device float *fac [[buffer(0)]],\n"
    "                        device const float *vals [[buffer(1)]],\n"
    "                        device const uint *items [[buffer(2)]],\n"
    "                        device const Sni *sni [[buffer(3)]],\n"
    "                        constant FP &P [[buffer(4)]],\n"
    "                        device const uint *asrc [[buffer(5)]],\n"
    "                        device const uint *adst [[buffer(6)]],\n"
    "                        device atomic_uint *mst [[buffer(7)]],\n"
    "                        uint2 tg [[threadgroup_position_in_grid]],\n"
    "                        uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    device const uint *I = items + P.item_off + tg.x * 4u;\n"
    "    const Sni S = sni[I[0]];\n"
    "    const uint b = tg.y;\n"
    "    device float *F = fac + (ulong)b * P.factor_floats + S.lx;\n"
    "    device const float *v = vals + (ulong)b * P.nnz;\n"
    "    bool bad = false;\n"
    "    for (uint t = I[2] + tid; t < I[2] + I[3]; t += TG) {\n"
    "        const float x = v[asrc[t]];\n"
    "        if (!isfinite(x)) bad = true;\n"
    "        F[adst[t]] += x;\n"
    "    }\n"
    "    if (bad) flag_or(mst, b, ST_NONFIN);\n"
    "}\n"
    "\n"
    "// Extend-add of one child's update block per item: columns [I[1], I[1]+I[2]).\n"
    "kernel void dss_extadd(device float *fac [[buffer(0)]],\n"
    "                       device float *upd [[buffer(1)]],\n"
    "                       device const uint *items [[buffer(2)]],\n"
    "                       device const Sni *sni [[buffer(3)]],\n"
    "                       constant FP &P [[buffer(4)]],\n"
    "                       device const uint *relmap [[buffer(5)]],\n"
    "                       uint2 tg [[threadgroup_position_in_grid]],\n"
    "                       uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    device const uint *I = items + P.item_off + tg.x * 4u;\n"
    "    const Sni C = sni[I[0]];\n"
    "    const Sni Q = sni[C.parent];\n"
    "    const uint b = tg.y;\n"
    "    const uint mc = C.nf - C.ns;\n"
    "    const uint pms = Q.nf - Q.ns;\n"
    "    device const uint *map = relmap + C.relmap;\n"
    "    device const float *Cc = upd + (ulong)b * P.upd_floats + C.uoff;\n"
    "    device float *F = fac + (ulong)b * P.factor_floats + Q.lx;\n"
    "    device float *U = F + (ulong)Q.nf * Q.ns;\n"
    "    device float *Cp = upd + (ulong)b * P.upd_floats + Q.uoff;\n"
    "    const bool lu = P.kind == 2u;\n"
    "    for (uint bb = I[1]; bb < I[1] + I[2]; bb++) {\n"
    "        const uint rb = map[bb];\n"
    "        const uint a0 = lu ? 0u : bb;\n"
    "        device const float *col = Cc + (ulong)bb * mc;\n"
    "        for (uint a = a0 + tid; a < mc; a += TG) {\n"
    "            const uint ra = map[a];\n"
    "            const float x = col[a];\n"
    "            if (rb < Q.ns) {\n"
    "                F[(ulong)rb * Q.nf + ra] += x;\n"
    "            } else if (ra < Q.ns) {\n"
    "                U[(ulong)(rb - Q.ns) * Q.ns + ra] += x;\n"
    "            } else {\n"
    "                Cp[(ulong)(rb - Q.ns) * pms + (ra - Q.ns)] += x;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// One panel of one front per threadgroup: Cholesky, Bunch-Kaufman LDL^T or\n"
    "// threshold partial pivoting LU, candidates restricted to the panel rows.\n"
    "kernel void dss_panel(device float *fac [[buffer(0)]],\n"
    "                      device const uint *items [[buffer(2)]],\n"
    "                      device const Sni *sni [[buffer(3)]],\n"
    "                      constant FP &P [[buffer(4)]],\n"
    "                      device const uint *pan [[buffer(5)]],\n"
    "                      device uint *lpiv [[buffer(6)]],\n"
    "                      device atomic_uint *mst [[buffer(7)]],\n"
    "                      uint2 tg [[threadgroup_position_in_grid]],\n"
    "                      uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    const uint s = items[P.item_off + tg.x];\n"
    "    const Sni S = sni[s];\n"
    "    const uint b = tg.y;\n"
    "    const uint nf = S.nf, ns = S.ns;\n"
    "    const uint ms = nf - ns;\n"
    "    const uint p0 = pan[S.pan + P.q], p1 = pan[S.pan + P.q + 1u];\n"
    "    device float *F = fac + (ulong)b * P.factor_floats + S.lx;\n"
    "    device float *U = F + (ulong)nf * ns;\n"
    "    device uint *lp = lpiv + (ulong)b * P.n + S.c0;\n"
    "    threadgroup float shv[4];\n"
    "    threadgroup uint shu[4];\n"
    "    threadgroup float vk[64];\n"
    "    uint flag = 0u;\n"
    "    if (P.kind == 0u) {\n"
    "        for (uint j = p0; j < p1; j++) {\n"
    "            device float *cj = F + (ulong)j * nf;\n"
    "            if (tid == 0u) {\n"
    "                const float d = cj[j];\n"
    "                float l;\n"
    "                if (!isfinite(d)) {\n"
    "                    flag |= ST_NONFIN;\n"
    "                    l = INFINITY;\n"
    "                } else if (!(d > 0.0f)) {\n"
    "                    flag |= ST_RANGE;\n"
    "                    l = INFINITY;\n"
    "                } else {\n"
    "                    l = sqrt(d);\n"
    "                }\n"
    "                cj[j] = l;\n"
    "                shv[0] = l;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            const float l = shv[0];\n"
    "            for (uint i = j + 1u + tid; i < nf; i += TG) cj[i] = cj[i] / l;\n"
    "            threadgroup_barrier(mem_flags::mem_device);\n"
    "            for (uint k = j + 1u; k < p1; k++) {\n"
    "                const float lk = cj[k];\n"
    "                device float *ck = F + (ulong)k * nf;\n"
    "                for (uint i = k + tid; i < nf; i += TG) ck[i] = fma(-cj[i], lk, ck[i]);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device);\n"
    "        }\n"
    "    } else if (P.kind == 1u) {\n"
    "        const float alpha = 0.6403882032022076f;\n"
    "        const bool allow = (P.flags & 1u) != 0u;\n"
    "        uint j = p0;\n"
    "        while (j < p1) {\n"
    "            device float *cj = F + (ulong)j * nf;\n"
    "            if (tid == 0u) {\n"
    "                const float ajj = fabs(cj[j]);\n"
    "                uint r = j;\n"
    "                float lam = 0.0f;\n"
    "                for (uint i = j + 1u; i < p1; i++) {\n"
    "                    if (fabs(cj[i]) > lam) {\n"
    "                        lam = fabs(cj[i]);\n"
    "                        r = i;\n"
    "                    }\n"
    "                }\n"
    "                uint two = 0u, sw = j;\n"
    "                if (!isfinite(ajj) || !isfinite(lam)) {\n"
    "                    flag |= ST_NONFIN;\n"
    "                } else if (!(ajj >= alpha * lam)) {\n"
    "                    float sig = 0.0f;\n"
    "                    for (uint k = j; k < r; k++) sig = fmax(sig, fabs(F[(ulong)k * nf + r]));\n"
    "                    for (uint i = r + 1u; i < p1; i++) sig = fmax(sig, fabs(F[(ulong)r * nf + i]));\n"
    "                    if (!isfinite(sig)) {\n"
    "                        flag |= ST_NONFIN;\n"
    "                    } else if (ajj >= alpha * lam * (lam / sig)) {\n"
    "                        sw = j;\n"
    "                    } else if (fabs(F[(ulong)r * nf + r]) >= alpha * sig) {\n"
    "                        sw = r;\n"
    "                    } else {\n"
    "                        two = 1u;\n"
    "                        sw = r;\n"
    "                    }\n"
    "                }\n"
    "                shu[0] = two;\n"
    "                shu[1] = sw;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            const uint two = shu[0], sw = shu[1];\n"
    "            const uint a = two ? j + 1u : j;\n"
    "            if (sw != a) {\n"
    "                for (uint c = tid; c < a; c += TG) {\n"
    "                    const float t = F[(ulong)c * nf + a];\n"
    "                    F[(ulong)c * nf + a] = F[(ulong)c * nf + sw];\n"
    "                    F[(ulong)c * nf + sw] = t;\n"
    "                }\n"
    "                for (uint k = a + 1u + tid; k < sw; k += TG) {\n"
    "                    const float t = F[(ulong)a * nf + k];\n"
    "                    F[(ulong)a * nf + k] = F[(ulong)k * nf + sw];\n"
    "                    F[(ulong)k * nf + sw] = t;\n"
    "                }\n"
    "                for (uint i = sw + 1u + tid; i < nf; i += TG) {\n"
    "                    const float t = F[(ulong)a * nf + i];\n"
    "                    F[(ulong)a * nf + i] = F[(ulong)sw * nf + i];\n"
    "                    F[(ulong)sw * nf + i] = t;\n"
    "                }\n"
    "                if (tid == 0u) {\n"
    "                    const float t = F[(ulong)a * nf + a];\n"
    "                    F[(ulong)a * nf + a] = F[(ulong)sw * nf + sw];\n"
    "                    F[(ulong)sw * nf + sw] = t;\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device);\n"
    "            if (!two) {\n"
    "                if (tid == 0u) lp[j] = sw;\n"
    "                for (uint k = j + 1u + tid; k < p1; k += TG) vk[k - p0] = cj[k];\n"
    "                const float d = cj[j];\n"
    "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                if (d == 0.0f || !isfinite(d)) {\n"
    "                    if (tid == 0u) {\n"
    "                        if (!isfinite(d)) {\n"
    "                            flag |= ST_NONFIN;\n"
    "                        } else if (!allow) {\n"
    "                            flag |= ST_RANGE;\n"
    "                            cj[j] = INFINITY;\n"
    "                        }\n"
    "                    }\n"
    "                    for (uint i = j + 1u + tid; i < nf; i += TG) cj[i] = 0.0f;\n"
    "                } else {\n"
    "                    for (uint i = j + 1u + tid; i < nf; i += TG) cj[i] = cj[i] / d;\n"
    "                    threadgroup_barrier(mem_flags::mem_device);\n"
    "                    for (uint k = j + 1u; k < p1; k++) {\n"
    "                        const float v = vk[k - p0];\n"
    "                        device float *ck = F + (ulong)k * nf;\n"
    "                        for (uint i = k + tid; i < nf; i += TG) ck[i] = fma(-cj[i], v, ck[i]);\n"
    "                    }\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_device);\n"
    "                j += 1u;\n"
    "                continue;\n"
    "            }\n"
    "            if (tid == 0u) {\n"
    "                lp[j] = j | PIV_TWO;\n"
    "                lp[j + 1u] = sw;\n"
    "            }\n"
    "            device float *cj1 = cj + nf;\n"
    "            for (uint k = j + 2u + tid; k < p1; k += TG) {\n"
    "                vk[2u * (k - p0) - 0u] = cj[k];\n"
    "                vk[2u * (k - p0) + 1u] = cj1[k];\n"
    "            }\n"
    "            const float av = cj[j], bv = cj[j + 1u], cv = cj1[j + 1u];\n"
    "            const float d11 = cv / bv, d22 = av / bv;\n"
    "            const float den = (d11 * d22 - 1.0f) * bv;\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            if (!(den != 0.0f) || !isfinite(den)) {\n"
    "                if (tid == 0u) {\n"
    "                    if (!isfinite(den)) {\n"
    "                        flag |= ST_NONFIN;\n"
    "                    } else if (!allow) {\n"
    "                        flag |= ST_RANGE;\n"
    "                        cj[j] = INFINITY;\n"
    "                        cj1[j + 1u] = INFINITY;\n"
    "                        cj[j + 1u] = 0.0f;\n"
    "                    } else {\n"
    "                        cj[j] = 0.0f;\n"
    "                        cj1[j + 1u] = 0.0f;\n"
    "                        cj[j + 1u] = 0.0f;\n"
    "                    }\n"
    "                }\n"
    "                for (uint i = j + 2u + tid; i < nf; i += TG) {\n"
    "                    cj[i] = 0.0f;\n"
    "                    cj1[i] = 0.0f;\n"
    "                }\n"
    "            } else {\n"
    "                for (uint i = j + 2u + tid; i < nf; i += TG) {\n"
    "                    const float x = cj[i], y = cj1[i];\n"
    "                    cj[i] = (d11 * x - y) / den;\n"
    "                    cj1[i] = (d22 * y - x) / den;\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_device);\n"
    "                for (uint k = j + 2u; k < p1; k++) {\n"
    "                    const float vx = vk[2u * (k - p0)], vy = vk[2u * (k - p0) + 1u];\n"
    "                    device float *ck = F + (ulong)k * nf;\n"
    "                    for (uint i = k + tid; i < nf; i += TG) ck[i] = ck[i] - cj[i] * vx - cj1[i] * vy;\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device);\n"
    "            j += 2u;\n"
    "        }\n"
    "    } else {\n"
    "        const float tau = P.tau;\n"
    "        for (uint j = p0; j < p1; j++) {\n"
    "            device float *cj = F + (ulong)j * nf;\n"
    "            if (tid == 0u) {\n"
    "                uint r = j;\n"
    "                float mx = fabs(cj[j]);\n"
    "                for (uint i = j + 1u; i < p1; i++) {\n"
    "                    if (fabs(cj[i]) > mx) {\n"
    "                        mx = fabs(cj[i]);\n"
    "                        r = i;\n"
    "                    }\n"
    "                }\n"
    "                if (!isfinite(mx)) flag |= ST_NONFIN;\n"
    "                if (fabs(cj[j]) >= tau * mx) r = j;\n"
    "                lp[j] = r;\n"
    "                shu[0] = r;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            const uint r = shu[0];\n"
    "            if (r != j) {\n"
    "                for (uint c = tid; c < ns; c += TG) {\n"
    "                    const float t = F[(ulong)c * nf + j];\n"
    "                    F[(ulong)c * nf + j] = F[(ulong)c * nf + r];\n"
    "                    F[(ulong)c * nf + r] = t;\n"
    "                }\n"
    "                for (uint c = tid; c < ms; c += TG) {\n"
    "                    const float t = U[(ulong)c * ns + j];\n"
    "                    U[(ulong)c * ns + j] = U[(ulong)c * ns + r];\n"
    "                    U[(ulong)c * ns + r] = t;\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device);\n"
    "            if (tid == 0u) {\n"
    "                float d = cj[j];\n"
    "                if (d == 0.0f) {\n"
    "                    flag |= ST_RANGE;\n"
    "                    d = INFINITY;\n"
    "                    cj[j] = d;\n"
    "                } else if (!isfinite(d)) {\n"
    "                    flag |= ST_NONFIN;\n"
    "                }\n"
    "                shv[0] = d;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            const float d = shv[0];\n"
    "            for (uint i = j + 1u + tid; i < nf; i += TG) cj[i] = cj[i] / d;\n"
    "            threadgroup_barrier(mem_flags::mem_device);\n"
    "            for (uint k = j + 1u; k < p1; k++) {\n"
    "                device float *ck = F + (ulong)k * nf;\n"
    "                const float uk = ck[j];\n"
    "                for (uint i = j + 1u + tid; i < nf; i += TG) ck[i] = fma(-cj[i], uk, ck[i]);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device);\n"
    "        }\n"
    "        // U rows of the panel for the trailing L-block columns and U12.\n"
    "        const uint ncol = (ns - p1) + ms;\n"
    "        for (uint c = tid; c < ncol; c += TG) {\n"
    "            device float *x = c < ns - p1 ? F + (ulong)(p1 + c) * nf + p0\n"
    "                                          : U + (ulong)(c - (ns - p1)) * ns + p0;\n"
    "            for (uint k = p0; k < p1; k++) {\n"
    "                const float xk = x[k - p0];\n"
    "                device const float *lk = F + (ulong)k * nf;\n"
    "                for (uint i = k + 1u; i < p1; i++) x[i - p0] = fma(-lk[i], xk, x[i - p0]);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (flag != 0u) flag_or(mst, b, flag);\n"
    "}\n"
    "\n"
    "// W = L D entry (c, k) of an LDL^T front.\n"
    "static inline float wval(device const float *F, uint nf, device const uint *lp,\n"
    "                         uint c, uint k)\n"
    "{\n"
    "    const float lck = F[(ulong)k * nf + c];\n"
    "    if ((lp[k] & PIV_TWO) != 0u) {\n"
    "        const float raw_a = F[(ulong)k * nf + k], raw_b = F[(ulong)k * nf + k + 1u];\n"
    "        const float a = isfinite(raw_a) ? raw_a : 0.0f;\n"
    "        const float b = isfinite(raw_b) ? raw_b : 0.0f;\n"
    "        return lck * a + F[(ulong)(k + 1u) * nf + c] * b;\n"
    "    }\n"
    "    if (k > 0u && (lp[k - 1u] & PIV_TWO) != 0u) {\n"
    "        const float raw_b = F[(ulong)(k - 1u) * nf + k], raw_c = F[(ulong)k * nf + k];\n"
    "        const float b = isfinite(raw_b) ? raw_b : 0.0f;\n"
    "        const float cc = isfinite(raw_c) ? raw_c : 0.0f;\n"
    "        return F[(ulong)(k - 1u) * nf + c] * b + lck * cc;\n"
    "    }\n"
    "    const float d = F[(ulong)k * nf + k];\n"
    "    return lck * (isfinite(d) ? d : 0.0f);\n"
    "}\n"
    "\n"
    "// 32 x 32 tile of a trailing update C -= A B^T per threadgroup of 128.\n"
    "// items: front, region (0 L block after panel q, 1 update block, 2 U12 after\n"
    "// panel q), first row, first column; rows and columns are front-relative\n"
    "// (update-block-relative for region 1).\n"
    "kernel void dss_update(device float *fac [[buffer(0)]],\n"
    "                       device float *upd [[buffer(1)]],\n"
    "                       device const uint *items [[buffer(2)]],\n"
    "                       device const Sni *sni [[buffer(3)]],\n"
    "                       constant FP &P [[buffer(4)]],\n"
    "                       device const uint *pan [[buffer(5)]],\n"
    "                       device const uint *lpiv [[buffer(6)]],\n"
    "                       uint2 tg [[threadgroup_position_in_grid]],\n"
    "                       uint tid [[thread_index_in_threadgroup]],\n"
    "                       uint sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    device const uint *I = items + P.item_off + tg.x * 4u;\n"
    "    const Sni S = sni[I[0]];\n"
    "    const uint region = I[1], i0 = I[2], j0 = I[3];\n"
    "    const uint b = tg.y;\n"
    "    const uint nf = S.nf, ns = S.ns, ms = nf - ns;\n"
    "    device float *F = fac + (ulong)b * P.factor_floats + S.lx;\n"
    "    device float *U = F + (ulong)nf * ns;\n"
    "    device float *Cb = upd + (ulong)b * P.upd_floats + S.uoff;\n"
    "    device const uint *lp = lpiv + (ulong)b * P.n + S.c0;\n"
    "    const bool sym = P.kind != 2u;\n"
    "    uint k0, k1, rend, cend;\n"
    "    if (region == 1u) {\n"
    "        k0 = 0u;\n"
    "        k1 = ns;\n"
    "        rend = ms;\n"
    "        cend = ms;\n"
    "    } else {\n"
    "        k0 = pan[S.pan + P.q];\n"
    "        k1 = pan[S.pan + P.q + 1u];\n"
    "        rend = region == 0u ? nf : ns;\n"
    "        cend = region == 0u ? ns : ms;\n"
    "    }\n"
    "    threadgroup float As[32 * 32];\n"
    "    threadgroup float Bs[32 * 32];\n"
    "    threadgroup float Cs[32 * 32];\n"
    "    const uint ro = (sg >> 1) * 16u, co = (sg & 1u) * 16u;\n"
    "    simdgroup_float8x8 acc00 = simdgroup_float8x8(0.0f), acc01 = simdgroup_float8x8(0.0f);\n"
    "    simdgroup_float8x8 acc10 = simdgroup_float8x8(0.0f), acc11 = simdgroup_float8x8(0.0f);\n"
    "    for (uint kc = k0; kc < k1; kc += 32u) {\n"
    "        const uint kw = min(32u, k1 - kc);\n"
    "        for (uint e = tid; e < 1024u; e += 128u) {\n"
    "            const uint r = e >> 5, k = e & 31u;\n"
    "            float av = 0.0f, bv = 0.0f;\n"
    "            if (k < kw) {\n"
    "                const uint kk = kc + k;\n"
    "                const uint ia = i0 + r, ic = j0 + r;\n"
    "                if (ia < rend) {\n"
    "                    const uint arow = region == 1u ? ns + ia : ia;\n"
    "                    av = F[(ulong)kk * nf + arow];\n"
    "                }\n"
    "                if (ic < cend) {\n"
    "                    if (region == 2u || (!sym && region == 1u)) {\n"
    "                        bv = U[(ulong)ic * ns + kk];\n"
    "                    } else if (!sym) {\n"
    "                        bv = F[(ulong)ic * nf + kk];\n"
    "                    } else {\n"
    "                        const uint crow = region == 1u ? ns + ic : ic;\n"
    "                        bv = P.kind == 1u ? wval(F, nf, lp, crow, kk) : F[(ulong)kk * nf + crow];\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            As[r * 32u + k] = av;\n"
    "            Bs[k * 32u + r] = bv;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint k = 0u; k < 32u; k += 8u) {\n"
    "            simdgroup_float8x8 a0, a1, b0, b1;\n"
    "            simdgroup_load(a0, As + (ro + 0u) * 32u + k, 32u);\n"
    "            simdgroup_load(a1, As + (ro + 8u) * 32u + k, 32u);\n"
    "            simdgroup_load(b0, Bs + k * 32u + co + 0u, 32u);\n"
    "            simdgroup_load(b1, Bs + k * 32u + co + 8u, 32u);\n"
    "            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);\n"
    "            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);\n"
    "            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);\n"
    "            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    simdgroup_store(acc00, Cs + (ro + 0u) * 32u + co + 0u, 32u);\n"
    "    simdgroup_store(acc01, Cs + (ro + 0u) * 32u + co + 8u, 32u);\n"
    "    simdgroup_store(acc10, Cs + (ro + 8u) * 32u + co + 0u, 32u);\n"
    "    simdgroup_store(acc11, Cs + (ro + 8u) * 32u + co + 8u, 32u);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint e = tid; e < 1024u; e += 128u) {\n"
    "        const uint r = e >> 5, c = e & 31u;\n"
    "        const uint i = i0 + r, jj = j0 + c;\n"
    "        if (i >= rend || jj >= cend) continue;\n"
    "        if (sym && region != 2u && i < jj) continue;\n"
    "        device float *dst;\n"
    "        if (region == 0u) {\n"
    "            dst = F + (ulong)jj * nf + i;\n"
    "        } else if (region == 1u) {\n"
    "            dst = Cb + (ulong)jj * ms + i;\n"
    "        } else {\n"
    "            dst = U + (ulong)jj * ns + i;\n"
    "        }\n"
    "        *dst = *dst - Cs[r * 32u + c];\n"
    "    }\n"
    "}\n"
    "\n"
    "// Overflow- and underflow-free scaled sum-of-squares helpers: (sc, ssq)\n"
    "// represents sum(v^2) = sc^2 * ssq with sc = max(|v|) and direct / sc.\n"
    "static inline void ssq_add(thread float &sc, thread float &ssq, float v)\n"
    "{\n"
    "    const float a = fabs(v);\n"
    "    if (!isfinite(a) || !isfinite(sc)) {\n"
    "        sc = (isnan(a) || isnan(sc)) ? NAN : INFINITY;\n"
    "        ssq = 1.0f;\n"
    "        return;\n"
    "    }\n"
    "    if (a == 0.0f) return;\n"
    "    if (a > sc) {\n"
    "        const float r = sc / a;\n"
    "        ssq = fma(ssq, r * r, 1.0f);\n"
    "        sc = a;\n"
    "    } else {\n"
    "        const float r = a / sc;\n"
    "        ssq = fma(r, r, ssq);\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void ssq_merge(thread float &sc, thread float &ssq, float s2, float q2)\n"
    "{\n"
    "    if (!isfinite(sc) || !isfinite(s2)) {\n"
    "        sc = (isnan(sc) || isnan(s2)) ? NAN : INFINITY;\n"
    "        ssq = 1.0f;\n"
    "        return;\n"
    "    }\n"
    "    if (s2 == 0.0f) return;\n"
    "    if (s2 > sc) {\n"
    "        const float r = sc / s2;\n"
    "        ssq = fma(ssq, r * r, q2);\n"
    "        sc = s2;\n"
    "    } else if (sc > 0.0f) {\n"
    "        const float r = s2 / sc;\n"
    "        ssq = fma(q2, r * r, ssq);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Per matrix: caller-visible pivots, log|det|, sign, inertia and the\n"
    "// diagonal's scaled sum of squares and peak. One threadgroup per matrix.\n"
    "kernel void dss_finalize(device const float *fac [[buffer(0)]],\n"
    "                         device const uint *lpiv [[buffer(1)]],\n"
    "                         device const Sni *sni [[buffer(3)]],\n"
    "                         constant FP &P [[buffer(4)]],\n"
    "                         device int *piv [[buffer(5)]],\n"
    "                         device float *det [[buffer(6)]],\n"
    "                         device uint *inert [[buffer(7)]],\n"
    "                         device float *mstats [[buffer(8)]],\n"
    "                         constant uint &nsn [[buffer(9)]],\n"
    "                         uint tg [[threadgroup_position_in_grid]],\n"
    "                         uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    const uint b = tg;\n"
    "    device const float *Fb = fac + (ulong)b * P.factor_floats;\n"
    "    device const uint *lp = lpiv + (ulong)b * P.n;\n"
    "    if ((P.outs & 1u) != 0u && P.kind != 0u) {\n"
    "        for (uint g = P.n + tid; g < P.piv_stride; g += TG) {\n"
    "            piv[(ulong)b * P.piv_stride + g] = 0;\n"
    "        }\n"
    "    }\n"
    "    float ld_hi = 0.0f, ld_lo = 0.0f, sq = 0.0f, pk = 0.0f;\n"
    "    uint neg = 0u, npos = 0u, nneg = 0u, nzero = 0u;\n"
    "    for (uint s = tid; s < nsn; s += TG) {\n"
    "        const Sni S = sni[s];\n"
    "        device const float *F = Fb + S.lx;\n"
    "        for (uint j = 0u; j < S.ns; j++) {\n"
    "            const float d = F[(ulong)j * S.nf + j];\n"
    "            const uint g = S.c0 + j;\n"
    "            ssq_add(pk, sq, d);\n"
    "            float term;\n"
    "            if (P.kind == 0u) {\n"
    "                term = 2.0f * log(d);\n"
    "            } else if (P.kind == 2u) {\n"
    "                if ((P.outs & 1u) != 0u) {\n"
    "                    piv[(ulong)b * P.piv_stride + g] = int(S.c0 + lp[g]);\n"
    "                }\n"
    "                if (lp[g] != j) neg ^= 1u;\n"
    "                if (d < 0.0f) neg ^= 1u;\n"
    "                term = log(fabs(d));\n"
    "            } else if ((lp[g] & PIV_TWO) != 0u && j + 1u < S.ns) {\n"
    "                const float bb = F[(ulong)j * S.nf + j + 1u];\n"
    "                const float c = F[(ulong)(j + 1u) * S.nf + j + 1u];\n"
    "                // det = a c - b^2 in a scaled form that keeps its sign.\n"
    "                const float m = fmax(fmax(fabs(d), fabs(c)), fabs(bb));\n"
    "                const float det2 = m > 0.0f ? (d / m) * (c / m) - (bb / m) * (bb / m) : 0.0f;\n"
    "                ssq_add(pk, sq, c);\n"
    "                const int code = -int(S.c0 + lp[g + 1u]) - 1;\n"
    "                if ((P.outs & 1u) != 0u) {\n"
    "                    piv[(ulong)b * P.piv_stride + g] = code;\n"
    "                    piv[(ulong)b * P.piv_stride + g + 1u] = code;\n"
    "                }\n"
    "                if (det2 < 0.0f) {\n"
    "                    npos++;\n"
    "                    nneg++;\n"
    "                    neg ^= 1u;\n"
    "                } else if (det2 > 0.0f) {\n"
    "                    if (d + c > 0.0f) npos += 2u; else nneg += 2u;\n"
    "                } else {\n"
    "                    nzero += 2u;\n"
    "                }\n"
    "                term = (m > 0.0f && det2 != 0.0f) ? (log(fabs(det2)) + 2.0f * log(m)) : 0.0f;\n"
    "                j++;\n"
    "            } else {\n"
    "                if ((P.outs & 1u) != 0u) piv[(ulong)b * P.piv_stride + g] = int(S.c0 + lp[g]);\n"
    "                if (d > 0.0f) {\n"
    "                    npos++;\n"
    "                } else if (d < 0.0f) {\n"
    "                    nneg++;\n"
    "                    neg ^= 1u;\n"
    "                } else {\n"
    "                    nzero++;\n"
    "                }\n"
    "                term = d != 0.0f ? log(fabs(d)) : 0.0f;\n"
    "            }\n"
    "            const float t = ld_hi + term;\n"
    "            const float bp = t - ld_hi;\n"
    "            ld_lo += (ld_hi - (t - bp)) + (term - bp);\n"
    "            ld_hi = t;\n"
    "        }\n"
    "    }\n"
    "    threadgroup float rs[4][TG];\n"
    "    threadgroup uint ru[4][TG];\n"
    "    rs[0][tid] = ld_hi;\n"
    "    rs[1][tid] = ld_lo;\n"
    "    rs[2][tid] = sq;\n"
    "    rs[3][tid] = pk;\n"
    "    ru[0][tid] = neg;\n"
    "    ru[1][tid] = npos;\n"
    "    ru[2][tid] = nneg;\n"
    "    ru[3][tid] = nzero;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float hi = 0.0f, lo = 0.0f, q = 0.0f, p = 0.0f;\n"
    "        uint ng = 0u, a = 0u, bn = 0u, z = 0u;\n"
    "        for (uint t = 0u; t < TG; t++) {\n"
    "            const float term = rs[0][t];\n"
    "            const float u = hi + term;\n"
    "            const float bp = u - hi;\n"
    "            lo += (hi - (u - bp)) + (term - bp) + rs[1][t];\n"
    "            hi = u;\n"
    "            ssq_merge(p, q, rs[3][t], rs[2][t]);\n"
    "            ng ^= ru[0][t];\n"
    "            a += ru[1][t];\n"
    "            bn += ru[2][t];\n"
    "            z += ru[3][t];\n"
    "        }\n"
    "        float ldv = hi + lo;\n"
    "        float sgn = ng ? -1.0f : 1.0f;\n"
    "        if (z > 0u) {\n"
    "            ldv = -INFINITY;\n"
    "            sgn = 0.0f;\n"
    "        }\n"
    "        if ((P.outs & 2u) != 0u) {\n"
    "            det[2u * b] = ldv;\n"
    "            det[2u * b + 1u] = sgn;\n"
    "        }\n"
    "        if ((P.outs & 4u) != 0u) {\n"
    "            inert[3u * b] = a;\n"
    "            inert[3u * b + 1u] = bn;\n"
    "            inert[3u * b + 2u] = z;\n"
    "        }\n"
    "        mstats[8u * b] = q;\n"
    "        mstats[8u * b + 1u] = p;\n"
    "        mstats[8u * b + 2u] = ldv;\n"
    "        mstats[8u * b + 3u] = sgn;\n"
    "        mstats[8u * b + 4u] = float(a);\n"
    "        mstats[8u * b + 5u] = float(bn);\n"
    "        mstats[8u * b + 6u] = float(z);\n"
    "        mstats[8u * b + 7u] = 0.0f;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Summary over a batch: {rms, peak, aux, status}. cfg: items, values per\n"
    "// item for the rms, mode (0 factor: aux is item 0's log|det|, status from\n"
    "// the flags; 1 solve: aux is the worst residual, a non-finite X is\n"
    "// BM_ERR_NONFINITE), stats stride.\n"
    "kernel void dss_summary(device const float *mstats [[buffer(0)]],\n"
    "                        device const uint *mst [[buffer(1)]],\n"
    "                        device float *sum_out [[buffer(2)]],\n"
    "                        constant uint4 &cfg [[buffer(3)]],\n"
    "                        uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    threadgroup float q[TG];\n"
    "    threadgroup float p[TG];\n"
    "    threadgroup float w[TG];\n"
    "    threadgroup uint f[TG];\n"
    "    float sq = 0.0f, pk = 0.0f, wr = 0.0f;\n"
    "    uint fl = 0u;\n"
    "    for (uint b = tid; b < cfg.x; b += TG) {\n"
    "        device const float *m = mstats + (ulong)b * cfg.w;\n"
    "        ssq_merge(pk, sq, m[1], m[0]);\n"
    "        if (cfg.z == 1u) wr = (isnan(m[2]) || isnan(wr)) ? NAN : fmax(wr, m[2]);\n"
    "        if (cfg.z == 0u) fl |= mst[b];\n"
    "    }\n"
    "    q[tid] = sq;\n"
    "    p[tid] = pk;\n"
    "    w[tid] = wr;\n"
    "    f[tid] = fl;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float a = 0.0f, b = 0.0f, c = 0.0f;\n"
    "        uint d = 0u;\n"
    "        for (uint t = 0u; t < TG; t++) {\n"
    "            ssq_merge(b, a, p[t], q[t]);\n"
    "            c = (isnan(w[t]) || isnan(c)) ? NAN : fmax(c, w[t]);\n"
    "            d |= f[t];\n"
    "        }\n"
    "        if (cfg.z == 1u && !isfinite(b)) d |= ST_NONFIN;\n"
    "        const float cnt = float(max(cfg.x * cfg.y, 1u));\n"
    "        sum_out[0] = b * sqrt(a / cnt);\n"
    "        sum_out[1] = b;\n"
    "        sum_out[2] = cfg.z == 1u ? c : mstats[2];\n"
    "        sum_out[3] = (d & ST_NONFIN) != 0u ? 1.0f : ((d & ST_RANGE) != 0u ? 2.0f : 0.0f);\n"
    "    }\n"
    "}\n";
}

static NSString *dss_msl_part2(void)
{
    return @
    "\n"
    "struct SP {\n"
    "    uint n;\n"
    "    uint K;\n"
    "    uint factor_floats;\n"
    "    uint uvf;\n"
    "    uint piv_stride;\n"
    "    uint kind;\n"
    "    uint op;       // 0 full solve, 1 L, 2 L^T, 3 U\n"
    "    uint udiag;\n"
    "    uint item_off;\n"
    "    uint kc;       // columns per threadgroup\n"
    "    uint nnz;\n"
    "    uint full;     // permute in and out through perm\n"
    "};\n"
    "\n"
    "#define MAXK 16u\n"
    "\n"
    "// Bit j set when column j of front S starts a 2x2 pivot, from the caller\n"
    "// pivots; a bit a column keeps the threadgroup memory small.\n"
    "static inline bool is_two(threadgroup const uint *two, uint j)\n"
    "{\n"
    "    return ((two[j >> 5u] >> (j & 31u)) & 1u) != 0u;\n"
    "}\n"
    "\n"
    "static inline void pair_map(device const int *pg, uint s0, uint ns,\n"
    "                            threadgroup uint *two, uint tid)\n"
    "{\n"
    "    if (tid == 0u) {\n"
    "        for (uint w = 0u; w < (ns + 31u) / 32u; w++) two[w] = 0u;\n"
    "        for (uint j = 0u; j < ns; j++) {\n"
    "            if (pg[s0 + j] < 0) {\n"
    "                two[j >> 5u] |= 1u << (j & 31u);\n"
    "                j++;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void swaps_fwd(device float *ys, device const int *pg, uint s0,\n"
    "                             uint ns, threadgroup const uint *two)\n"
    "{\n"
    "    for (uint j = 0u; j < ns; j++) {\n"
    "        const int p = pg[s0 + j];\n"
    "        uint a = j, r;\n"
    "        if (is_two(two, j)) {\n"
    "            a = j + 1u;\n"
    "            r = uint(-p - 1) - s0;\n"
    "        } else {\n"
    "            r = uint(p) - s0;\n"
    "        }\n"
    "        if (r != a) {\n"
    "            const float t = ys[a];\n"
    "            ys[a] = ys[r];\n"
    "            ys[r] = t;\n"
    "        }\n"
    "        if (is_two(two, j)) j++;\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void swaps_inv(device float *ys, device const int *pg, uint s0,\n"
    "                             uint ns, threadgroup const uint *two)\n"
    "{\n"
    "    uint j = ns;\n"
    "    while (j > 0u) {\n"
    "        j--;\n"
    "        uint a = j, r;\n"
    "        if (j > 0u && is_two(two, j - 1u)) {\n"
    "            r = uint(-pg[s0 + j] - 1) - s0;\n"
    "            j--;\n"
    "        } else {\n"
    "            r = uint(pg[s0 + j]) - s0;\n"
    "        }\n"
    "        if (r != a) {\n"
    "            const float t = ys[a];\n"
    "            ys[a] = ys[r];\n"
    "            ys[r] = t;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void dss_perm_in(device const float *bsrc [[buffer(0)]],\n"
    "                        device float *y [[buffer(1)]],\n"
    "                        device const uint *perm [[buffer(2)]],\n"
    "                        constant SP &P [[buffer(4)]],\n"
    "                        uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    const uint i = gid.x;\n"
    "    if (i >= P.n) return;\n"
    "    const ulong col = (ulong)gid.y * P.n;\n"
    "    y[col + i] = bsrc[col + (P.full ? perm[i] : i)];\n"
    "}\n"
    "\n"
    "kernel void dss_perm_out(device const float *y [[buffer(0)]],\n"
    "                         device float *x [[buffer(1)]],\n"
    "                         device const uint *perm [[buffer(2)]],\n"
    "                         constant SP &P [[buffer(4)]],\n"
    "                         uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    const uint i = gid.x;\n"
    "    if (i >= P.n) return;\n"
    "    const ulong col = (ulong)gid.y * P.n;\n"
    "    x[col + (P.full ? perm[i] : i)] = y[col + i];\n"
    "}\n"
    "\n"
    "// x += ldexp(correction, -sc) (correction in y, elimination order).\n"
    "kernel void dss_axpy(device const float *y [[buffer(0)]],\n"
    "                     device float *x [[buffer(1)]],\n"
    "                     device const uint *perm [[buffer(2)]],\n"
    "                     device const float *cstats [[buffer(3)]],\n"
    "                     constant SP &P [[buffer(4)]],\n"
    "                     uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    const uint i = gid.x;\n"
    "    if (i >= P.n) return;\n"
    "    const ulong col = (ulong)gid.y * P.n;\n"
    "    const uint d = P.full ? perm[i] : i;\n"
    "    const int sc = P.full ? int(cstats[4u * gid.y + 3u]) : 0;\n"
    "    x[col + d] = x[col + d] + (sc != 0 ? ldexp(y[col + i], -sc) : y[col + i]);\n"
    "}\n"
    "\n"
    "// Forward step for the fronts of one level: grid (front, column chunk, B).\n"
    "// The w x w diagonal block of a panel, column j at Ld + 33 j.\n"
    "static void stage_diag(device const float *F, uint nf, uint p0, uint w,\n"
    "                       threadgroup float *Ld, uint tid)\n"
    "{\n"
    "    for (uint e = tid; e < w * w; e += TG) {\n"
    "        const uint j = e / w, i = e - j * w;\n"
    "        Ld[j * 33u + i] = F[(ulong)(p0 + j) * nf + p0 + i];\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void dss_fwd(device const float *fac [[buffer(0)]],\n"
    "                    device float *y [[buffer(1)]],\n"
    "                    device const uint *items [[buffer(2)]],\n"
    "                    device const Sni *sni [[buffer(3)]],\n"
    "                    constant SP &P [[buffer(4)]],\n"
    "                    device const uint *pan [[buffer(5)]],\n"
    "                    device const int *piv [[buffer(6)]],\n"
    "                    device const uint *relmap [[buffer(7)]],\n"
    "                    device const uint *child [[buffer(8)]],\n"
    "                    device float *t [[buffer(9)]],\n"
    "                    uint3 tg [[threadgroup_position_in_grid]],\n"
    "                    uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    const Sni S = sni[items[P.item_off + tg.x]];\n"
    "    const uint b = tg.z;\n"
    "    const uint k0 = tg.y * P.kc;\n"
    "    const uint kn = min(P.kc, P.K - k0);\n"
    "    const uint ns = S.ns, nf = S.nf, ms = nf - ns, s0 = S.c0;\n"
    "    device const float *F = fac + (ulong)b * P.factor_floats + S.lx;\n"
    "    device const int *pg = piv + (ulong)b * P.piv_stride;\n"
    "    device float *yb = y + ((ulong)b * P.K + k0) * P.n;\n"
    "    device float *tb = t + ((ulong)b * P.K + k0) * P.uvf;\n"
    "    threadgroup uint two[256];\n"
    "    threadgroup float Ld[32u * 33u];\n"
    "    threadgroup float Yd[8u * 32u];\n"
    "    threadgroup float Ys[8u * 128u];\n"
    "    const uint sg = tid / 32u, ln = tid % 32u;\n"
    "    const bool pv = P.kind != 0u;\n"
    "    if (pv) pair_map(pg, s0, ns, two, tid);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (pv && P.op == 1u && tid < kn) swaps_inv(yb + (ulong)tid * P.n + s0, pg, s0, ns, two);\n"
    "    for (uint e = tid; e < ms * kn; e += TG) {\n"
    "        const uint k = e / ms, a = e - k * ms;\n"
    "        tb[(ulong)k * P.uvf + S.uvec + a] = 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device);\n"
    "    for (uint c = S.child; c < S.child + S.nchild; c++) {\n"
    "        const Sni C = sni[child[c]];\n"
    "        const uint mc = C.nf - C.ns;\n"
    "        device const uint *map = relmap + C.relmap;\n"
    "        for (uint e = tid; e < mc * kn; e += TG) {\n"
    "            const uint k = e / mc, a = e - k * mc;\n"
    "            const float v = tb[(ulong)k * P.uvf + C.uvec + a];\n"
    "            const uint ra = map[a];\n"
    "            if (ra < ns) {\n"
    "                yb[(ulong)k * P.n + s0 + ra] += v;\n"
    "            } else {\n"
    "                tb[(ulong)k * P.uvf + S.uvec + ra - ns] += v;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device);\n"
    "    }\n"
    "    if (pv && tid < kn) swaps_fwd(yb + (ulong)tid * P.n + s0, pg, s0, ns, two);\n"
    "    threadgroup_barrier(mem_flags::mem_device);\n"
    "    const bool udiag = P.udiag != 0u;\n"
    "    for (uint q = 0u; q < S.npan; q++) {\n"
    "        const uint p0 = pan[S.pan + q], p1 = pan[S.pan + q + 1u], w = p1 - p0;\n"
    "        stage_diag(F, nf, p0, w, Ld, tid);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        // One simdgroup per column, its thread i holding row p0 + i: every\n"
    "        // row takes its terms for j ascending as the column sweep does.\n"
    "        if (sg < kn) {\n"
    "            device float *ys = yb + (ulong)sg * P.n + s0;\n"
    "            float yl = ln < w ? ys[p0 + ln] : 0.0f;\n"
    "            for (uint j = 0u; j < w; j++) {\n"
    "                if (!udiag && ln == j) yl = yl / Ld[j * 33u + j];\n"
    "                const float xj = simd_broadcast(yl, (ushort)j);\n"
    "                const uint skip = (pv && j + 1u < w && is_two(two, p0 + j)) ? j + 1u : j;\n"
    "                if (ln > skip && ln < w) yl = fma(-Ld[j * 33u + ln], xj, yl);\n"
    "            }\n"
    "            if (ln < w) {\n"
    "                ys[p0 + ln] = yl;\n"
    "                Yd[sg * 32u + ln] = yl;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        if (kn == 8u) {\n"
    "            // A row at a time across the eight columns, each entry of F\n"
    "            // read once for all of them; every value keeps its order.\n"
    "            for (uint i = p1 + tid; i < ns; i += TG) {\n"
    "                float v[8];\n"
    "                for (uint k = 0u; k < 8u; k++) v[k] = yb[(ulong)k * P.n + s0 + i];\n"
    "                for (uint j = 0u; j < w; j++) {\n"
    "                    const float f = F[(ulong)(p0 + j) * nf + i];\n"
    "                    for (uint k = 0u; k < 8u; k++) v[k] = fma(-f, Yd[k * 32u + j], v[k]);\n"
    "                }\n"
    "                for (uint k = 0u; k < 8u; k++) yb[(ulong)k * P.n + s0 + i] = v[k];\n"
    "            }\n"
    "        } else {\n"
    "            const uint rows = ns - p1;\n"
    "            for (uint e = tid; e < rows * kn; e += TG) {\n"
    "                const uint k = e / rows, i = p1 + (e - k * rows);\n"
    "                device float *ys = yb + (ulong)k * P.n + s0;\n"
    "                threadgroup const float *xk = Yd + k * 32u;\n"
    "                float v = ys[i];\n"
    "                for (uint j = 0u; j < w; j++) v = fma(-F[(ulong)(p0 + j) * nf + i], xk[j], v);\n"
    "                ys[i] = v;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device);\n"
    "    }\n"
    "    if (kn == 8u) {\n"
    "        for (uint j0 = 0u; j0 < ns; j0 += 128u) {\n"
    "            const uint jn = min(128u, ns - j0);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint e = tid; e < 8u * jn; e += TG) {\n"
    "                const uint k = e / jn, j = e - k * jn;\n"
    "                Ys[k * 128u + j] = yb[(ulong)k * P.n + s0 + j0 + j];\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint a = tid; a < ms; a += TG) {\n"
    "                device float *ta = tb + S.uvec + a;\n"
    "                float v[8];\n"
    "                for (uint k = 0u; k < 8u; k++) v[k] = ta[(ulong)k * P.uvf];\n"
    "                for (uint j = 0u; j < jn; j++) {\n"
    "                    const float f = F[(ulong)(j0 + j) * nf + ns + a];\n"
    "                    for (uint k = 0u; k < 8u; k++) v[k] = fma(-f, Ys[k * 128u + j], v[k]);\n"
    "                }\n"
    "                for (uint k = 0u; k < 8u; k++) ta[(ulong)k * P.uvf] = v[k];\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "        for (uint e = tid; e < ms * kn; e += TG) {\n"
    "            const uint k = e / ms, a = e - k * ms;\n"
    "            device const float *ys = yb + (ulong)k * P.n + s0;\n"
    "            float v = tb[(ulong)k * P.uvf + S.uvec + a];\n"
    "            for (uint j = 0u; j < ns; j++) v = fma(-F[(ulong)j * nf + ns + a], ys[j], v);\n"
    "            tb[(ulong)k * P.uvf + S.uvec + a] = v;\n"
    "        }\n"
    "    }\n"
    "    // The pivot blocks scale z only after every row of t has read it.\n"
    "    threadgroup_barrier(mem_flags::mem_device);\n"
    "    if (P.kind == 1u && P.op == 0u && tid < kn) {\n"
    "        device float *ys = yb + (ulong)tid * P.n + s0;\n"
    "        for (uint j = 0u; j < ns; j++) {\n"
    "            device const float *cj = F + (ulong)j * nf;\n"
    "            if (is_two(two, j)) {\n"
    "                const float a = cj[j], bb = cj[j + 1u], c = cj[nf + j + 1u];\n"
    "                const float d11 = c / bb, d22 = a / bb;\n"
    "                const float den = (d11 * d22 - 1.0f) * bb;\n"
    "                const float u = ys[j], v = ys[j + 1u];\n"
    "                if (den != 0.0f && isfinite(den)) {\n"
    "                    ys[j] = (d11 * u - v) / den;\n"
    "                    ys[j + 1u] = (d22 * v - u) / den;\n"
    "                } else {\n"
    "                    ys[j] = 0.0f;\n"
    "                    ys[j + 1u] = 0.0f;\n"
    "                }\n"
    "                j++;\n"
    "            } else {\n"
    "                ys[j] = cj[j] != 0.0f ? ys[j] / cj[j] : 0.0f;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Backward step for the fronts of one level.\n"
    "kernel void dss_bwd(device const float *fac [[buffer(0)]],\n"
    "                    device float *y [[buffer(1)]],\n"
    "                    device const uint *items [[buffer(2)]],\n"
    "                    device const Sni *sni [[buffer(3)]],\n"
    "                    constant SP &P [[buffer(4)]],\n"
    "                    device const uint *pan [[buffer(5)]],\n"
    "                    device const int *piv [[buffer(6)]],\n"
    "                    device const uint *rowsv [[buffer(7)]],\n"
    "                    uint3 tg [[threadgroup_position_in_grid]],\n"
    "                    uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    const Sni S = sni[items[P.item_off + tg.x]];\n"
    "    const uint b = tg.z;\n"
    "    const uint k0 = tg.y * P.kc;\n"
    "    const uint kn = min(P.kc, P.K - k0);\n"
    "    const uint ns = S.ns, nf = S.nf, ms = nf - ns, s0 = S.c0;\n"
    "    device const float *F = fac + (ulong)b * P.factor_floats + S.lx;\n"
    "    device const int *pg = piv + (ulong)b * P.piv_stride;\n"
    "    device float *yb = y + ((ulong)b * P.K + k0) * P.n;\n"
    "    device const uint *rows = rowsv + S.rows + ns;\n"
    "    threadgroup uint two[256];\n"
    "    threadgroup float Ld[32u * 33u];\n"
    "    threadgroup float Ys[8u * 128u];\n"
    "    const uint sg = tid / 32u, ln = tid % 32u;\n"
    "    const bool pv = P.kind == 1u;\n"
    "    if (pv) pair_map(pg, s0, ns, two, tid);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const bool udiag = P.udiag != 0u;\n"
    "    if (P.kind == 2u) {\n"
    "        device const float *U = F + (ulong)nf * ns;\n"
    "        if (kn == 8u) {\n"
    "            for (uint a0 = 0u; a0 < ms; a0 += 128u) {\n"
    "                const uint an = min(128u, ms - a0);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint e = tid; e < 8u * an; e += TG) {\n"
    "                    const uint k = e / an, a = e - k * an;\n"
    "                    Ys[k * 128u + a] = yb[(ulong)k * P.n + rows[a0 + a]];\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint i = tid; i < ns; i += TG) {\n"
    "                    float v[8];\n"
    "                    for (uint k = 0u; k < 8u; k++) v[k] = yb[(ulong)k * P.n + s0 + i];\n"
    "                    for (uint a = 0u; a < an; a++) {\n"
    "                        const float f = U[(ulong)(a0 + a) * ns + i];\n"
    "                        for (uint k = 0u; k < 8u; k++) v[k] = fma(-f, Ys[k * 128u + a], v[k]);\n"
    "                    }\n"
    "                    for (uint k = 0u; k < 8u; k++) yb[(ulong)k * P.n + s0 + i] = v[k];\n"
    "                }\n"
    "            }\n"
    "        } else {\n"
    "            for (uint e = tid; e < ns * kn; e += TG) {\n"
    "                const uint k = e / ns, i = e - k * ns;\n"
    "                device float *yk = yb + (ulong)k * P.n;\n"
    "                float v = yk[s0 + i];\n"
    "                for (uint a = 0u; a < ms; a++) v = fma(-U[(ulong)a * ns + i], yk[rows[a]], v);\n"
    "                yk[s0 + i] = v;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device);\n"
    "        for (uint qq = S.npan; qq > 0u; qq--) {\n"
    "            const uint p0 = pan[S.pan + qq - 1u], p1 = pan[S.pan + qq], w = p1 - p0;\n"
    "            stage_diag(F, nf, p0, w, Ld, tid);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (sg < kn) {\n"
    "                device float *ys = yb + (ulong)sg * P.n + s0;\n"
    "                float yl = ln < w ? ys[p0 + ln] : 0.0f;\n"
    "                for (uint j = w; j-- > 0u;) {\n"
    "                    if (!udiag && ln == j) yl = yl / Ld[j * 33u + j];\n"
    "                    const float xj = simd_broadcast(yl, (ushort)j);\n"
    "                    if (ln < j) yl = fma(-Ld[j * 33u + ln], xj, yl);\n"
    "                }\n"
    "                if (ln < w) ys[p0 + ln] = yl;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            if (kn == 8u) {\n"
    "                for (uint e = tid; e < 8u * w; e += TG) {\n"
    "                    const uint k = e / w, j = e - k * w;\n"
    "                    Ys[k * 128u + j] = yb[(ulong)k * P.n + s0 + p0 + j];\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint i = tid; i < p0; i += TG) {\n"
    "                    float v[8];\n"
    "                    for (uint k = 0u; k < 8u; k++) v[k] = yb[(ulong)k * P.n + s0 + i];\n"
    "                    for (uint j = 0u; j < w; j++) {\n"
    "                        const float f = F[(ulong)(p0 + j) * nf + i];\n"
    "                        for (uint k = 0u; k < 8u; k++) v[k] = fma(-f, Ys[k * 128u + j], v[k]);\n"
    "                    }\n"
    "                    for (uint k = 0u; k < 8u; k++) yb[(ulong)k * P.n + s0 + i] = v[k];\n"
    "                }\n"
    "            } else {\n"
    "                for (uint e = tid; e < p0 * kn; e += TG) {\n"
    "                    const uint k = e / p0, i = e - k * p0;\n"
    "                    device float *ys = yb + (ulong)k * P.n + s0;\n"
    "                    float v = ys[i];\n"
    "                    for (uint j = p0; j < p1; j++) v = fma(-F[(ulong)j * nf + i], ys[j], v);\n"
    "                    ys[i] = v;\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device);\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    // One simdgroup a row of the front: the lanes read its column of L\n"
    "    // in order and the sums meet in simd_sum.\n"
    "    for (uint a0 = 0u; a0 < ms; a0 += 128u) {\n"
    "        const uint an = min(128u, ms - a0);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint e = tid; e < kn * an; e += TG) {\n"
    "            const uint k = e / an, a = e - k * an;\n"
    "            Ys[k * 128u + a] = yb[(ulong)k * P.n + rows[a0 + a]];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint i = sg; i < ns; i += TG / 32u) {\n"
    "            device const float *ci = F + (ulong)i * nf + ns + a0;\n"
    "            float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};\n"
    "            for (uint a = ln; a < an; a += 32u) {\n"
    "                const float f = ci[a];\n"
    "                for (uint k = 0u; k < 8u; k++) v[k] = fma(f, Ys[k * 128u + a], v[k]);\n"
    "            }\n"
    "            for (uint k = 0u; k < 8u; k++) v[k] = simd_sum(v[k]);\n"
    "            for (uint k = 0u; k < kn; k++) {\n"
    "                if (ln == k) yb[(ulong)k * P.n + s0 + i] -= v[k];\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device);\n"
    "    for (uint qq = S.npan; qq > 0u; qq--) {\n"
    "        const uint p0 = pan[S.pan + qq - 1u], p1 = pan[S.pan + qq];\n"
    "        const uint w = p1 - p0;\n"
    "        for (uint i = p0 + sg; i < p1; i += TG / 32u) {\n"
    "            device const float *ci = F + (ulong)i * nf;\n"
    "            float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};\n"
    "            for (uint r = p1 + ln; r < ns; r += 32u) {\n"
    "                const float f = ci[r];\n"
    "                for (uint k = 0u; k < 8u; k++) {\n"
    "                    if (k < kn) v[k] = fma(f, yb[(ulong)k * P.n + s0 + r], v[k]);\n"
    "                }\n"
    "            }\n"
    "            for (uint k = 0u; k < 8u; k++) v[k] = simd_sum(v[k]);\n"
    "            for (uint k = 0u; k < kn; k++) {\n"
    "                if (ln == k) yb[(ulong)k * P.n + s0 + i] -= v[k];\n"
    "            }\n"
    "        }\n"
    "        stage_diag(F, nf, p0, w, Ld, tid);\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        // Row j sums its terms for i ascending, as the column sweep does,\n"
    "        // reading the solved rows from the lanes that hold them.\n"
    "        if (sg < kn) {\n"
    "            device float *ys = yb + (ulong)sg * P.n + s0;\n"
    "            float yl = ln < w ? ys[p0 + ln] : 0.0f;\n"
    "            for (uint j = w; j-- > 0u;) {\n"
    "                float v = simd_broadcast(yl, (ushort)j);\n"
    "                uint i = j + 1u;\n"
    "                if (pv && i < w && is_two(two, p0 + j)) i++;\n"
    "                for (; i < w; i++) v = fma(-Ld[j * 33u + i], simd_broadcast(yl, (ushort)i), v);\n"
    "                v = udiag ? v : v / Ld[j * 33u + j];\n"
    "                if (ln == j) yl = v;\n"
    "            }\n"
    "            if (ln < w) ys[p0 + ln] = yl;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device);\n"
    "    }\n"
    "    if (pv && tid < kn) swaps_inv(yb + (ulong)tid * P.n + s0, pg, s0, ns, two);\n"
    "}\n"
    "\n"
    "// Interchanges of every front applied in order (forward) or undone, for\n"
    "// the triangular solves in the factor's pivoted space.\n"
    "kernel void dss_swaps(device float *y [[buffer(1)]],\n"
    "                      device const Sni *sni [[buffer(3)]],\n"
    "                      constant SP &P [[buffer(4)]],\n"
    "                      device const int *piv [[buffer(6)]],\n"
    "                      constant uint &inverse [[buffer(7)]],\n"
    "                      uint3 tg [[threadgroup_position_in_grid]],\n"
    "                      uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    const Sni S = sni[tg.x];\n"
    "    const uint b = tg.z;\n"
    "    const uint k0 = tg.y * P.kc;\n"
    "    const uint kn = min(P.kc, P.K - k0);\n"
    "    device const int *pg = piv + (ulong)b * P.piv_stride;\n"
    "    threadgroup uint two[256];\n"
    "    pair_map(pg, S.c0, S.ns, two, tid);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid < kn) {\n"
    "        device float *ys = y + ((ulong)b * P.K + k0 + tid) * P.n + S.c0;\n"
    "        if (inverse != 0u) {\n"
    "            swaps_inv(ys, pg, S.c0, S.ns, two);\n"
    "        } else {\n"
    "            swaps_fwd(ys, pg, S.c0, S.ns, two);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void two_sum(thread float &hi, thread float &lo, float v)\n"
    "{\n"
    "    const float s = hi + v;\n"
    "    const float bp = s - hi;\n"
    "    lo += (hi - (s - bp)) + (v - bp);\n"
    "    hi = s;\n"
    "}\n"
    "\n"
    "static inline void two_prod_add(thread float &hi, thread float &lo, float a, float x)\n"
    "{\n"
    "    const float p = a * x;\n"
    "    const float e = fma(a, x, -p);\n"
    "    two_sum(hi, lo, p);\n"
    "    lo += e;\n"
    "}\n"
    "\n"
    "// r = ldexp(b - A x, sc) in float-float, A in the caller's order; r goes\n"
    "// to y in elimination order, with power-of-2 exponent sc stored in\n"
    "// cstats[4*bk + 3] to keep residuals out of subnormal FTZ and overflow.\n"
    "kernel void dss_resid(device const float *vals [[buffer(0)]],\n"
    "                      device const float *x [[buffer(1)]],\n"
    "                      device const float *bsrc [[buffer(2)]],\n"
    "                      device float *y [[buffer(3)]],\n"
    "                      constant SP &P [[buffer(4)]],\n"
    "                      device const uint *fptr [[buffer(5)]],\n"
    "                      device const uint *fcol [[buffer(6)]],\n"
    "                      device const uint *fval [[buffer(7)]],\n"
    "                      device const uint *iperm [[buffer(8)]],\n"
    "                      device float *cstats [[buffer(9)]],\n"
    "                      uint tg [[threadgroup_position_in_grid]],\n"
    "                      uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    const uint bk = tg;\n"
    "    const uint b = bk / P.K;\n"
    "    device const float *v = vals + (ulong)b * P.nnz;\n"
    "    device const float *xc = x + (ulong)bk * P.n;\n"
    "    device const float *bc = bsrc + (ulong)bk * P.n;\n"
    "    float bmax = 0.0f, amax = 0.0f;\n"
    "    for (uint i = tid; i < P.n; i += TG) {\n"
    "        bmax = fmax(bmax, fabs(bc[i]));\n"
    "        for (uint t = fptr[i]; t < fptr[i + 1u]; t++) amax = fmax(amax, fabs(v[fval[t]]));\n"
    "    }\n"
    "    threadgroup float rm[2][TG];\n"
    "    threadgroup int shsc;\n"
    "    rm[0][tid] = bmax;\n"
    "    rm[1][tid] = amax;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float bm = 0.0f, am = 0.0f;\n"
    "        for (uint q = 0u; q < TG; q++) {\n"
    "            bm = fmax(bm, rm[0][q]);\n"
    "            am = fmax(am, rm[1][q]);\n"
    "        }\n"
    "        int sc = 0;\n"
    "        if (bm > 0.0f && bm < 1e-18f && am < 1e18f) sc = 64;\n"
    "        else if ((bm > 1e18f || am > 1e18f) && bm > 1e-18f && am > 1e-18f) sc = -64;\n"
    "        shsc = sc;\n"
    "        cstats[4u * bk + 3u] = float(sc);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const int sc = shsc;\n"
    "    for (uint i = tid; i < P.n; i += TG) {\n"
    "        float hi = 0.0f, lo = 0.0f;\n"
    "        for (uint t = fptr[i]; t < fptr[i + 1u]; t++) {\n"
    "            const float a = sc != 0 ? ldexp(v[fval[t]], sc) : v[fval[t]];\n"
    "            two_prod_add(hi, lo, a, xc[fcol[t]]);\n"
    "        }\n"
    "        float rh = sc != 0 ? ldexp(bc[i], sc) : bc[i], rl = 0.0f;\n"
    "        two_sum(rh, rl, -hi);\n"
    "        rl -= lo;\n"
    "        y[(ulong)bk * P.n + iperm[i]] = rh + rl;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Triangle times x for the triangular solves' residual r = b - T x, with\n"
    "// float-float sums. L runs level by level like the forward step (t holds\n"
    "// what a front adds to its ancestors); L^T and U read x at the rows below\n"
    "// in pre-interchange labels from xp.\n"
    "kernel void dss_trmul(device const float *fac [[buffer(0)]],\n"
    "                      device const float *x [[buffer(1)]],\n"
    "                      device const uint *items [[buffer(2)]],\n"
    "                      device const Sni *sni [[buffer(3)]],\n"
    "                      constant SP &P [[buffer(4)]],\n"
    "                      device const float *bsrc [[buffer(5)]],\n"
    "                      device const int *piv [[buffer(6)]],\n"
    "                      device const uint *relmap [[buffer(7)]],\n"
    "                      device const uint *child [[buffer(8)]],\n"
    "                      device float *t [[buffer(9)]],\n"
    "                      device float *r [[buffer(10)]],\n"
    "                      device const float *xp [[buffer(11)]],\n"
    "                      device const uint *rowsv [[buffer(12)]],\n"
    "                      uint3 tg [[threadgroup_position_in_grid]],\n"
    "                      uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    const Sni S = sni[items[P.item_off + tg.x]];\n"
    "    const uint b = tg.z;\n"
    "    const uint k0 = tg.y * P.kc;\n"
    "    const uint kn = min(P.kc, P.K - k0);\n"
    "    const uint ns = S.ns, nf = S.nf, ms = nf - ns, s0 = S.c0;\n"
    "    device const float *F = fac + (ulong)b * P.factor_floats + S.lx;\n"
    "    device const int *pg = piv + (ulong)b * P.piv_stride;\n"
    "    const ulong cb = ((ulong)b * P.K + k0) * P.n;\n"
    "    threadgroup uint two[256];\n"
    "    const bool pv = P.kind != 0u;\n"
    "    if (pv) {\n"
    "        pair_map(pg, s0, ns, two, tid);\n"
    "    } else {\n"
    "        for (uint j = tid; j < (ns + 31u) / 32u; j += TG) two[j] = 0u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (P.kind != 1u) {\n"
    "        for (uint j = tid; j < (ns + 31u) / 32u; j += TG) two[j] = 0u;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    const bool udiag = P.udiag != 0u;\n"
    "    if (P.op == 1u) {\n"
    "        device float *tb = t + ((ulong)b * P.K + k0) * P.uvf;\n"
    "        device float *rb = r + cb;\n"
    "        // r holds the pulled contributions in pre-interchange order first.\n"
    "        for (uint e = tid; e < (ns + ms) * kn; e += TG) {\n"
    "            const uint k = e / (ns + ms), a = e - k * (ns + ms);\n"
    "            if (a < ns) {\n"
    "                rb[(ulong)k * P.n + s0 + a] = 0.0f;\n"
    "            } else {\n"
    "                tb[(ulong)k * P.uvf + S.uvec + a - ns] = 0.0f;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device);\n"
    "        for (uint c = S.child; c < S.child + S.nchild; c++) {\n"
    "            const Sni C = sni[child[c]];\n"
    "            const uint mc = C.nf - C.ns;\n"
    "            device const uint *map = relmap + C.relmap;\n"
    "            for (uint e = tid; e < mc * kn; e += TG) {\n"
    "                const uint k = e / mc, a = e - k * mc;\n"
    "                const float v = tb[(ulong)k * P.uvf + C.uvec + a];\n"
    "                const uint ra = map[a];\n"
    "                if (ra < ns) {\n"
    "                    rb[(ulong)k * P.n + s0 + ra] += v;\n"
    "                } else {\n"
    "                    tb[(ulong)k * P.uvf + S.uvec + ra - ns] += v;\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device);\n"
    "        }\n"
    "        if (pv && tid < kn) swaps_fwd(rb + (ulong)tid * P.n + s0, pg, s0, ns, two);\n"
    "        threadgroup_barrier(mem_flags::mem_device);\n"
    "        for (uint e = tid; e < (ns + ms) * kn; e += TG) {\n"
    "            const uint k = e / (ns + ms), i = e - k * (ns + ms);\n"
    "            device const float *xs = x + cb + (ulong)k * P.n + s0;\n"
    "            float hi = 0.0f, lo = 0.0f;\n"
    "            const uint jmax = i < ns ? i + 1u : ns;\n"
    "            for (uint j = 0u; j < jmax; j++) {\n"
    "                float l;\n"
    "                if (j == i) {\n"
    "                    l = udiag ? 1.0f : F[(ulong)j * nf + j];\n"
    "                } else if (i == j + 1u && is_two(two, j)) {\n"
    "                    continue;\n"
    "                } else {\n"
    "                    l = F[(ulong)j * nf + i];\n"
    "                }\n"
    "                two_prod_add(hi, lo, l, xs[j]);\n"
    "            }\n"
    "            if (i < ns) {\n"
    "                const ulong o = (ulong)k * P.n + s0 + i;\n"
    "                float rh = bsrc[cb + o], rl = 0.0f;\n"
    "                two_sum(rh, rl, -hi);\n"
    "                rl -= lo;\n"
    "                two_sum(rh, rl, -rb[o]);\n"
    "                rb[o] = rh + rl;\n"
    "            } else {\n"
    "                tb[(ulong)k * P.uvf + S.uvec + i - ns] += hi + lo;\n"
    "            }\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    device const uint *rows = rowsv + S.rows + ns;\n"
    "    for (uint e = tid; e < ns * kn; e += TG) {\n"
    "        const uint k = e / ns, i = e - k * ns;\n"
    "        device const float *xs = x + cb + (ulong)k * P.n + s0;\n"
    "        device const float *xk = xp + cb + (ulong)k * P.n;\n"
    "        float hi = 0.0f, lo = 0.0f;\n"
    "        if (P.op == 3u) {\n"
    "            device const float *U = F + (ulong)nf * ns;\n"
    "            for (uint j = i; j < ns; j++) {\n"
    "                const float u = (j == i && udiag) ? 1.0f : F[(ulong)j * nf + i];\n"
    "                two_prod_add(hi, lo, u, xs[j]);\n"
    "            }\n"
    "            for (uint a = 0u; a < ms; a++) two_prod_add(hi, lo, U[(ulong)a * ns + i], xk[rows[a]]);\n"
    "        } else {\n"
    "            device const float *ci = F + (ulong)i * nf;\n"
    "            two_prod_add(hi, lo, udiag ? 1.0f : ci[i], xs[i]);\n"
    "            uint j = i + 1u;\n"
    "            if (j < ns && is_two(two, i)) j++;\n"
    "            for (; j < ns; j++) two_prod_add(hi, lo, ci[j], xs[j]);\n"
    "            for (uint a = 0u; a < ms; a++) two_prod_add(hi, lo, ci[ns + a], xk[rows[a]]);\n"
    "        }\n"
    "        const ulong o = cb + (ulong)k * P.n + s0 + i;\n"
    "        float rh = bsrc[o], rl = 0.0f;\n"
    "        two_sum(rh, rl, -hi);\n"
    "        rl -= lo;\n"
    "        r[o] = rh + rl;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Per column: sum of squares and peak of x and, after a refinement, the\n"
    "// relative residual |b - A x| / (|A|_F |x| + |b|) (full solves) or\n"
    "// |r| / (|x| + |b|) (triangular solves, r precomputed in y).\n"
    "kernel void dss_colstats(device const float *x [[buffer(0)]],\n"
    "                         device const float *bsrc [[buffer(1)]],\n"
    "                         device const float *vals [[buffer(2)]],\n"
    "                         device const float *rres [[buffer(3)]],\n"
    "                         constant SP &P [[buffer(4)]],\n"
    "                         device const uint *fptr [[buffer(5)]],\n"
    "                         device const uint *fcol [[buffer(6)]],\n"
    "                         device const uint *fval [[buffer(7)]],\n"
    "                         device float *cstats [[buffer(8)]],\n"
    "                         constant uint &mode [[buffer(9)]],\n"
    "                         uint tg [[threadgroup_position_in_grid]],\n"
    "                         uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    // mode: 0 stats only, 1 full residual, 2 triangular residual in rres\n"
    "    const uint bk = tg;\n"
    "    const uint b = bk / P.K;\n"
    "    device const float *xc = x + (ulong)bk * P.n;\n"
    "    device const float *bc = bsrc + (ulong)bk * P.n;\n"
    "    device const float *v = vals + (ulong)b * P.nnz;\n"
    "    int sc = 0;\n"
    "    threadgroup float red[8][TG];\n"
    "    threadgroup uint bad[TG];\n"
    "    threadgroup int shsc;\n"
    "    if (mode == 1u) {\n"
    "        float bmax = 0.0f, amax = 0.0f;\n"
    "        for (uint i = tid; i < P.n; i += TG) {\n"
    "            bmax = fmax(bmax, fabs(bc[i]));\n"
    "            for (uint q = fptr[i]; q < fptr[i + 1u]; q++) amax = fmax(amax, fabs(v[fval[q]]));\n"
    "        }\n"
    "        red[0][tid] = bmax;\n"
    "        red[1][tid] = amax;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) {\n"
    "            float bm = 0.0f, am = 0.0f;\n"
    "            for (uint q = 0u; q < TG; q++) {\n"
    "                bm = fmax(bm, red[0][q]);\n"
    "                am = fmax(am, red[1][q]);\n"
    "            }\n"
    "            int s = 0;\n"
    "            if (bm > 0.0f && bm < 1e-18f && am < 1e18f) s = 64;\n"
    "            else if ((bm > 1e18f || am > 1e18f) && bm > 1e-18f && am > 1e-18f) s = -64;\n"
    "            shsc = s;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        sc = shsc;\n"
    "    }\n"
    "    float sx = 0.0f, qx = 0.0f, sr = 0.0f, qr = 0.0f;\n"
    "    float sb = 0.0f, qb = 0.0f, sa = 0.0f, qa = 0.0f;\n"
    "    bool nan_seen = false;\n"
    "    for (uint i = tid; i < P.n; i += TG) {\n"
    "        const float xi = xc[i];\n"
    "        ssq_add(sx, qx, xi);\n"
    "        if (!isfinite(xi)) nan_seen = true;\n"
    "        if (mode == 0u) continue;\n"
    "        const float bi = (mode == 1u && sc != 0) ? ldexp(bc[i], sc) : bc[i];\n"
    "        ssq_add(sb, qb, bi);\n"
    "        float ri;\n"
    "        if (mode == 1u) {\n"
    "            float hi = 0.0f, lo = 0.0f;\n"
    "            for (uint q = fptr[i]; q < fptr[i + 1u]; q++) {\n"
    "                const float a = sc != 0 ? ldexp(v[fval[q]], sc) : v[fval[q]];\n"
    "                two_prod_add(hi, lo, a, xc[fcol[q]]);\n"
    "                ssq_add(sa, qa, a);\n"
    "            }\n"
    "            float rh = bi, rl = 0.0f;\n"
    "            two_sum(rh, rl, -hi);\n"
    "            rl -= lo;\n"
    "            ri = rh + rl;\n"
    "        } else {\n"
    "            ri = rres[(ulong)bk * P.n + i];\n"
    "        }\n"
    "        ssq_add(sr, qr, ri);\n"
    "    }\n"
    "    red[0][tid] = sx;\n"
    "    red[1][tid] = qx;\n"
    "    red[2][tid] = sr;\n"
    "    red[3][tid] = qr;\n"
    "    red[4][tid] = sb;\n"
    "    red[5][tid] = qb;\n"
    "    red[6][tid] = sa;\n"
    "    red[7][tid] = qa;\n"
    "    bad[tid] = nan_seen ? 1u : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float px = 0.0f, xq = 0.0f, pr = 0.0f, rq = 0.0f;\n"
    "        float pb = 0.0f, bq = 0.0f, pa = 0.0f, aq = 0.0f;\n"
    "        uint nb = 0u;\n"
    "        for (uint q = 0u; q < TG; q++) {\n"
    "            ssq_merge(px, xq, red[0][q], red[1][q]);\n"
    "            if (mode != 0u) {\n"
    "                ssq_merge(pr, rq, red[2][q], red[3][q]);\n"
    "                ssq_merge(pb, bq, red[4][q], red[5][q]);\n"
    "                if (mode == 1u) ssq_merge(pa, aq, red[6][q], red[7][q]);\n"
    "            }\n"
    "            nb |= bad[q];\n"
    "        }\n"
    "        float rel = 0.0f;\n"
    "        if (mode != 0u) {\n"
    "            if (!isfinite(pr) || !isfinite(pb) || !isfinite(px) ||\n"
    "                (mode == 1u && !isfinite(pa))) {\n"
    "                rel = NAN;\n"
    "            } else if (pr > 0.0f) {\n"
    "                int er = 0;\n"
    "                const float mr = frexp(pr, er);\n"
    "                const float nr = mr * sqrt(rq);\n"
    "                const bool has1 = mode == 1u ? (pa > 0.0f && px > 0.0f) : (px > 0.0f);\n"
    "                const bool has2 = pb > 0.0f;\n"
    "                if (!has1 && !has2) {\n"
    "                    rel = pr * sqrt(rq);\n"
    "                } else {\n"
    "                    int e1 = 0, e2 = 0;\n"
    "                    float m1 = 0.0f, m2 = 0.0f;\n"
    "                    if (has1) {\n"
    "                        int ex = 0;\n"
    "                        const float mx = frexp(px, ex);\n"
    "                        if (mode == 1u) {\n"
    "                            int ea = 0;\n"
    "                            const float ma = frexp(pa, ea);\n"
    "                            m1 = ma * mx * sqrt(aq) * sqrt(xq);\n"
    "                            e1 = ea + ex;\n"
    "                        } else {\n"
    "                            m1 = mx * sqrt(xq);\n"
    "                            e1 = ex;\n"
    "                        }\n"
    "                    }\n"
    "                    if (has2) {\n"
    "                        const float mb = frexp(pb, e2);\n"
    "                        m2 = mb * sqrt(bq);\n"
    "                    }\n"
    "                    const int emax = has1 ? (has2 ? max(e1, e2) : e1) : e2;\n"
    "                    const float den = (has1 ? ldexp(m1, e1 - emax) : 0.0f) +\n"
    "                                      (has2 ? ldexp(m2, e2 - emax) : 0.0f);\n"
    "                    rel = den > 0.0f ? ldexp(nr / den, er - emax) : pr * sqrt(rq);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        cstats[4u * bk] = xq;\n"
    "        cstats[4u * bk + 1u] = nb ? NAN : px;\n"
    "        cstats[4u * bk + 2u] = rel;\n"
    "        cstats[4u * bk + 3u] = 0.0f;\n"
    "    }\n"
    "}\n";
}


// ---------------------------------------------------------------------------
// Pipelines
// ---------------------------------------------------------------------------

enum {
    K_ZERO = 0,
    K_SCATTER,
    K_EXTADD,
    K_PANEL,
    K_UPDATE,
    K_FINALIZE,
    K_SUMMARY,
    K_PERM_IN,
    K_PERM_OUT,
    K_AXPY,
    K_FWD,
    K_BWD,
    K_SWAPS,
    K_RESID,
    K_TRMUL,
    K_COLSTATS,
    K_COUNT
};

static const char *const k_dss_names[K_COUNT] = {
    "dss_zero",   "dss_scatter", "dss_extadd",   "dss_panel",
    "dss_update", "dss_finalize", "dss_summary", "dss_perm_in",
    "dss_perm_out", "dss_axpy",  "dss_fwd",      "dss_bwd",
    "dss_swaps",  "dss_resid",   "dss_trmul",    "dss_colstats"};

static const uint32_t k_dss_tg[K_COUNT] = {
    DSS_TG, DSS_TG, DSS_TG, DSS_TG, DSS_UPD_TG, DSS_TG, DSS_TG, DSS_TG,
    DSS_TG, DSS_TG, DSS_TG, DSS_TG, DSS_TG, DSS_TG, DSS_TG, DSS_TG};

typedef struct dss_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[K_COUNT];
} dss_gpu_cache;

static pthread_mutex_t g_dss_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static dss_gpu_cache *g_dss_caches[8];
static size_t g_dss_cache_count = 0u;

static void free_dss_cache(dss_gpu_cache *c)
{
    if (c == NULL) return;
    for (int i = 0; i < K_COUNT; i++) c->pso[i] = nil;
    c->lib = nil;
    c->dev = nil;
    free(c);
}

static __attribute__((destructor)) void gpu_dss_cache_cleanup(void)
{
    pthread_mutex_lock(&g_dss_cache_lock);
    for (size_t i = 0u; i < g_dss_cache_count; i++) {
        free_dss_cache(g_dss_caches[i]);
        g_dss_caches[i] = NULL;
    }
    g_dss_cache_count = 0u;
    pthread_mutex_unlock(&g_dss_cache_lock);
}

static dss_gpu_cache *get_or_build_cache(id<MTLDevice> dev, char *msg, size_t msz)
{
    pthread_mutex_lock(&g_dss_cache_lock);
    for (size_t i = 0u; i < g_dss_cache_count; i++) {
        if (g_dss_caches[i] != NULL && g_dss_caches[i]->dev == dev) {
            dss_gpu_cache *hit = g_dss_caches[i];
            pthread_mutex_unlock(&g_dss_cache_lock);
            return hit;
        }
    }
    if (g_dss_cache_count >= 8u) {
        set_msg(msg, msz, "too many Metal devices for the sparse solver cache");
        pthread_mutex_unlock(&g_dss_cache_lock);
        return NULL;
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSString *src = [NSString stringWithFormat:@"%@%@", dss_msl_part1(), dss_msl_part2()];
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        if (msg != NULL && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err ? err.localizedDescription.UTF8String : "unknown");
        }
        pthread_mutex_unlock(&g_dss_cache_lock);
        return NULL;
    }
    dss_gpu_cache *c = (dss_gpu_cache *)calloc(1u, sizeof *c);
    if (c == NULL) {
        set_msg(msg, msz, "out of memory for the sparse solver cache");
        pthread_mutex_unlock(&g_dss_cache_lock);
        return NULL;
    }
    c->dev = dev;
    c->lib = lib;
    for (int i = 0; i < K_COUNT; i++) {
        id<MTLFunction> fn = [lib newFunctionWithName:@(k_dss_names[i])];
        id<MTLComputePipelineState> pso = nil;
        if (fn != nil) pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (pso == nil || (uint32_t)pso.maxTotalThreadsPerThreadgroup < k_dss_tg[i]) {
            if (msg != NULL && msz > 0u) {
                snprintf(msg, msz, "pipeline %s unavailable", k_dss_names[i]);
            }
            free_dss_cache(c);
            pthread_mutex_unlock(&g_dss_cache_lock);
            return NULL;
        }
        c->pso[i] = pso;
    }
    g_dss_caches[g_dss_cache_count++] = c;
    pthread_mutex_unlock(&g_dss_cache_lock);
    return c;
}

// ---------------------------------------------------------------------------
// Plans: a symbolic analysis' tables on the device and its dispatch schedule
// ---------------------------------------------------------------------------

typedef struct dss_step {
    uint32_t kern;
    uint32_t q;
    uint32_t off;
    uint32_t cnt;
} dss_step;

typedef struct u32vec {
    uint32_t *p;
    size_t n;
    size_t cap;
} u32vec;

static int u32_push(u32vec *v, uint32_t x)
{
    if (v->n == v->cap) {
        const size_t cap = v->cap != 0u ? v->cap * 2u : 1024u;
        uint32_t *g = (uint32_t *)realloc(v->p, cap * sizeof(uint32_t));
        if (g == NULL) return 0;
        v->p = g;
        v->cap = cap;
    }
    v->p[v->n++] = x;
    return 1;
}

static int u32_push4(u32vec *v, uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{
    return u32_push(v, a) && u32_push(v, b) && u32_push(v, c) && u32_push(v, d);
}

typedef struct step_vec {
    dss_step *p;
    size_t n;
    size_t cap;
} step_vec;

static int step_push(step_vec *v, uint32_t kern, uint32_t q, size_t off, size_t cnt)
{
    if (cnt == 0u) return 1;
    if (v->n == v->cap) {
        const size_t cap = v->cap != 0u ? v->cap * 2u : 64u;
        dss_step *g = (dss_step *)realloc(v->p, cap * sizeof(dss_step));
        if (g == NULL) return 0;
        v->p = g;
        v->cap = cap;
    }
    v->p[v->n++] = (dss_step){kern, q, (uint32_t)off, (uint32_t)cnt};
    return 1;
}

@interface BmDssPlan : NSObject {
@public
    uint64_t uid;
    uint64_t sz[12];
    uint32_t *sni;      // host copies
    uint32_t *child;
    uint32_t *pan;
    uint32_t *lvl_ptr;
    uint32_t *lvl_sn;
    double *sub_flops;  // flops of each supernode's subtree
    double *own_flops;
    id<MTLBuffer> b_sni, b_rows, b_child, b_relmap, b_asrc, b_adst, b_pan;
    id<MTLBuffer> b_perm, b_iperm, b_fptr, b_fcol, b_fval;
    id<MTLBuffer> b_items;   // full schedule items, then the level lists
    step_vec steps;
    uint32_t lvl_off;
    uint32_t max_ns;
    // last subtree split: GPU-only fronts first, then the shared tops
    uint64_t split_key;
    id<MTLBuffer> split_items;
    step_vec split_steps[2];
    uint8_t *split_mask;     // fronts the CPU takes
    double split_gpu_flops;
    double split_cpu_flops;
}
@end

@implementation BmDssPlan
- (void)dealloc
{
    free(sni);
    free(child);
    free(pan);
    free(lvl_ptr);
    free(lvl_sn);
    free(sub_flops);
    free(own_flops);
    free(steps.p);
    free(split_steps[0].p);
    free(split_steps[1].p);
    free(split_mask);
}
@end

static double front_flops(const uint32_t *I, uint32_t lu)
{
    double f = 0.0;
    for (uint32_t t = 0u; t < I[SNI_NS]; t++) {
        const double m = (double)(I[SNI_NF] - t);
        f += m * m;
    }
    return lu ? 2.0 * f : f;
}

// Dispatch schedule of the levels' fronts that keep (NULL: every front).
static int build_steps(BmDssPlan *pl, const uint8_t *keep, u32vec *it, step_vec *sv)
{
    const uint32_t kind = (uint32_t)pl->sz[1];
    const int lu = kind == BM_DSS_KIND_UNSYM;
    const int sym = !lu;
    const uint32_t nlev = (uint32_t)pl->sz[4];
    uint32_t *list = (uint32_t *)malloc(((size_t)pl->sz[3] + 1u) * sizeof(uint32_t));
    if (list == NULL) return 0;
    int ok = 1;
    for (uint32_t l = 0u; l < nlev && ok; l++) {
        uint32_t cnt = 0u;
        for (uint32_t t = pl->lvl_ptr[l]; t < pl->lvl_ptr[l + 1u]; t++) {
            const uint32_t s = pl->lvl_sn[t];
            if (keep == NULL || keep[s] != 0u) list[cnt++] = s;
        }
        if (cnt == 0u) continue;
        size_t off = it->n;
        for (uint32_t q = 0u; q < cnt && ok; q++) {
            const uint32_t s = list[q];
            const uint32_t *I = pl->sni + (size_t)s * SNI_FIELDS;
            const uint32_t ns = I[SNI_NS], nf = I[SNI_NF], ms = nf - ns;
            const uint32_t t0 = nf * ns + (lu ? ns * ms : 0u);
            for (uint32_t a = 0u; a < t0 && ok; a += 4096u) {
                ok &= u32_push4(it, s, 0u, a, t0 - a < 4096u ? t0 - a : 4096u);
            }
            const uint32_t t1 = ms * ms;
            for (uint32_t a = 0u; a < t1 && ok; a += 4096u) {
                ok &= u32_push4(it, s, 1u, a, t1 - a < 4096u ? t1 - a : 4096u);
            }
        }
        ok &= step_push(sv, K_ZERO, 0u, off, (it->n - off) / 4u);
        off = it->n;
        for (uint32_t q = 0u; q < cnt && ok; q++) {
            const uint32_t s = list[q];
            const uint32_t *I = pl->sni + (size_t)s * SNI_FIELDS;
            const uint32_t e = I[SNI_ASM] + I[SNI_NASM];
            for (uint32_t a = I[SNI_ASM]; a < e && ok; a += 1024u) {
                ok &= u32_push4(it, s, 0u, a, e - a < 1024u ? e - a : 1024u);
            }
        }
        ok &= step_push(sv, K_SCATTER, 0u, off, (it->n - off) / 4u);
        uint32_t maxc = 0u, maxq = 0u;
        for (uint32_t q = 0u; q < cnt; q++) {
            const uint32_t *I = pl->sni + (size_t)list[q] * SNI_FIELDS;
            if (I[SNI_NCHILD] > maxc) maxc = I[SNI_NCHILD];
            if (I[SNI_NPAN] > maxq) maxq = I[SNI_NPAN];
        }
        for (uint32_t r = 0u; r < maxc && ok; r++) {
            off = it->n;
            for (uint32_t q = 0u; q < cnt && ok; q++) {
                const uint32_t *I = pl->sni + (size_t)list[q] * SNI_FIELDS;
                if (I[SNI_NCHILD] <= r) continue;
                const uint32_t c = pl->child[I[SNI_CHILD] + r];
                const uint32_t *J = pl->sni + (size_t)c * SNI_FIELDS;
                const uint32_t mc = J[SNI_NF] - J[SNI_NS];
                if (mc == 0u) continue;
                uint32_t step = 8192u / mc;
                if (step == 0u) step = 1u;
                for (uint32_t c0 = 0u; c0 < mc && ok; c0 += step) {
                    ok &= u32_push4(it, c, c0, mc - c0 < step ? mc - c0 : step, 0u);
                }
            }
            ok &= step_push(sv, K_EXTADD, 0u, off, (it->n - off) / 4u);
        }
        for (uint32_t pq = 0u; pq < maxq && ok; pq++) {
            off = it->n;
            for (uint32_t q = 0u; q < cnt && ok; q++) {
                const uint32_t *I = pl->sni + (size_t)list[q] * SNI_FIELDS;
                if (I[SNI_NPAN] > pq) ok &= u32_push(it, list[q]);
            }
            ok &= step_push(sv, K_PANEL, pq, off, it->n - off);
            off = it->n;
            for (uint32_t q = 0u; q < cnt && ok; q++) {
                const uint32_t s = list[q];
                const uint32_t *I = pl->sni + (size_t)s * SNI_FIELDS;
                if (I[SNI_NPAN] <= pq) continue;
                const uint32_t ns = I[SNI_NS], nf = I[SNI_NF], ms = nf - ns;
                const uint32_t p1 = pl->pan[I[SNI_PAN] + pq + 1u];
                for (uint32_t r0 = p1; r0 < nf && ok; r0 += 32u) {
                    for (uint32_t c0 = p1; c0 < ns && ok; c0 += 32u) {
                        if (sym && c0 > r0 + 31u) continue;
                        ok &= u32_push4(it, s, 0u, r0, c0);
                    }
                }
                if (lu) {
                    for (uint32_t r0 = p1; r0 < ns && ok; r0 += 32u) {
                        for (uint32_t c0 = 0u; c0 < ms && ok; c0 += 32u) {
                            ok &= u32_push4(it, s, 2u, r0, c0);
                        }
                    }
                }
            }
            ok &= step_push(sv, K_UPDATE, pq, off, (it->n - off) / 4u);
        }
        off = it->n;
        for (uint32_t q = 0u; q < cnt && ok; q++) {
            const uint32_t s = list[q];
            const uint32_t *I = pl->sni + (size_t)s * SNI_FIELDS;
            const uint32_t ms = I[SNI_NF] - I[SNI_NS];
            for (uint32_t r0 = 0u; r0 < ms && ok; r0 += 32u) {
                for (uint32_t c0 = 0u; c0 < ms && ok; c0 += 32u) {
                    if (sym && c0 > r0 + 31u) continue;
                    ok &= u32_push4(it, s, 1u, r0, c0);
                }
            }
        }
        ok &= step_push(sv, K_UPDATE, 0u, off, (it->n - off) / 4u);
    }
    free(list);
    return ok;
}

static id<MTLBuffer> upload_u32(id<MTLDevice> dev, const uint32_t *p, uint64_t count)
{
    const size_t bytes = (size_t)(count > 0u ? count : 1u) * sizeof(uint32_t);
    id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (b != nil && count > 0u) memcpy(b.contents, p, (size_t)count * sizeof(uint32_t));
    return b;
}

static BmDssPlan *build_plan(id<MTLDevice> dev, const bm_dss_symbolic *sym)
{
    BmDssPlan *pl = [[BmDssPlan alloc] init];
    if (pl == nil) return nil;
    bm_dss_sym_sizes(sym, pl->sz);
    pl->uid = pl->sz[0];
    const uint32_t nsn = (uint32_t)pl->sz[3], nlev = (uint32_t)pl->sz[4];
    uint64_t c_sni, c_child, c_pan, c_lp, c_ls;
    const uint32_t *t_sni = bm_dss_sym_table(sym, DSS_T_SNI, &c_sni);
    const uint32_t *t_child = bm_dss_sym_table(sym, DSS_T_CHILD, &c_child);
    const uint32_t *t_pan = bm_dss_sym_table(sym, DSS_T_PAN, &c_pan);
    const uint32_t *t_lp = bm_dss_sym_table(sym, DSS_T_LVL_PTR, &c_lp);
    const uint32_t *t_ls = bm_dss_sym_table(sym, DSS_T_LVL_SN, &c_ls);
    pl->sni = (uint32_t *)malloc((size_t)(c_sni + 1u) * sizeof(uint32_t));
    pl->child = (uint32_t *)malloc((size_t)(c_child + 1u) * sizeof(uint32_t));
    pl->pan = (uint32_t *)malloc((size_t)(c_pan + 1u) * sizeof(uint32_t));
    pl->lvl_ptr = (uint32_t *)malloc((size_t)(c_lp + 1u) * sizeof(uint32_t));
    pl->lvl_sn = (uint32_t *)malloc((size_t)(c_ls + 1u) * sizeof(uint32_t));
    pl->sub_flops = (double *)calloc((size_t)nsn + 1u, sizeof(double));
    pl->own_flops = (double *)calloc((size_t)nsn + 1u, sizeof(double));
    if (pl->sni == NULL || pl->child == NULL || pl->pan == NULL || pl->lvl_ptr == NULL ||
        pl->lvl_sn == NULL || pl->sub_flops == NULL || pl->own_flops == NULL) {
        return nil;
    }
    memcpy(pl->sni, t_sni, (size_t)c_sni * sizeof(uint32_t));
    memcpy(pl->child, t_child, (size_t)c_child * sizeof(uint32_t));
    memcpy(pl->pan, t_pan, (size_t)c_pan * sizeof(uint32_t));
    memcpy(pl->lvl_ptr, t_lp, (size_t)c_lp * sizeof(uint32_t));
    memcpy(pl->lvl_sn, t_ls, (size_t)c_ls * sizeof(uint32_t));
    const uint32_t lu = pl->sz[1] == BM_DSS_KIND_UNSYM;
    for (uint32_t s = 0u; s < nsn; s++) {
        const uint32_t *I = pl->sni + (size_t)s * SNI_FIELDS;
        pl->own_flops[s] = front_flops(I, lu);
        pl->sub_flops[s] += pl->own_flops[s];
        if (I[SNI_PARENT] != DSS_NONE) pl->sub_flops[I[SNI_PARENT]] += pl->sub_flops[s];
        if (I[SNI_NS] > pl->max_ns) pl->max_ns = I[SNI_NS];
    }
    static const uint32_t ids[12] = {DSS_T_SNI, DSS_T_ROWS, DSS_T_CHILD, DSS_T_RELMAP,
                                     DSS_T_ASM_SRC, DSS_T_ASM_DST, DSS_T_PAN, DSS_T_PERM,
                                     DSS_T_IPERM, DSS_T_FPTR, DSS_T_FCOL, DSS_T_FVAL};
    id<MTLBuffer> bufs[12];
    for (int i = 0; i < 12; i++) {
        uint64_t cnt = 0u;
        const uint32_t *p = bm_dss_sym_table(sym, ids[i], &cnt);
        bufs[i] = upload_u32(dev, p, cnt);
        if (bufs[i] == nil) return nil;
    }
    pl->b_sni = bufs[0];
    pl->b_rows = bufs[1];
    pl->b_child = bufs[2];
    pl->b_relmap = bufs[3];
    pl->b_asrc = bufs[4];
    pl->b_adst = bufs[5];
    pl->b_pan = bufs[6];
    pl->b_perm = bufs[7];
    pl->b_iperm = bufs[8];
    pl->b_fptr = bufs[9];
    pl->b_fcol = bufs[10];
    pl->b_fval = bufs[11];
    u32vec it = {NULL, 0u, 0u};
    int ok = build_steps(pl, NULL, &it, &pl->steps);
    pl->lvl_off = (uint32_t)it.n;
    for (uint32_t t = 0u; ok && t < pl->lvl_ptr[nlev]; t++) ok &= u32_push(&it, pl->lvl_sn[t]);
    if (ok && it.n > UINT32_MAX) ok = 0;
    if (ok) pl->b_items = upload_u32(dev, it.p, it.n);
    free(it.p);
    if (!ok || pl->b_items == nil) return nil;
    return pl;
}

// ---------------------------------------------------------------------------
// Scratch pool
// ---------------------------------------------------------------------------

enum {
    SC_UPD = 0,   // update blocks (factor) / work columns (solve)
    SC_LPIV,      // front-local pivots (factor) / update vectors (solve)
    SC_MST,       // per matrix flags
    SC_MSTATS,    // per matrix or column stats
    SC_SUM,       // summary
    SC_XP,        // solve: pre-interchange x
    SC_DUMMY,
    SC_CNT
};

@interface BmDssScratch : NSObject {
@public
    id<MTLBuffer> _b[SC_CNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic) uint64_t doneSig;
@end

@implementation BmDssScratch
@end

static int ensure_buf(BmDssScratch *sc, id<MTLDevice> dev, int idx, size_t bytes)
{
    if (bytes < 64u) bytes = 64u;
    if (sc->_b[idx] != nil && sc->_b[idx].length >= bytes) return 1;
    sc->_b[idx] = nil;
    sc->_b[idx] = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    return sc->_b[idx] != nil;
}

@interface BmDssScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmDssScratch *> *_slots;
}
- (BmDssScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmDssScratch *)sc;
@end

@implementation BmDssScratchPool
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
- (BmDssScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmDssScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmDssScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmDssScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmDssScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Handle
// ---------------------------------------------------------------------------

enum { DSS_HOP_FACTOR = 0, DSS_HOP_SOLVE = 1, DSS_HOP_COUNT = 2 };

typedef struct dss_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    // A single factorization cannot be cut into proportional shares: the
    // fronts above the split wait for both sides. Its HETERO calls time the
    // CPU alone, the subtree split and the GPU alone and run the fastest.
    double tune_ns[3];
    uint32_t tune_calls;
} dss_hetero_state;

enum { DSS_TUNE_CPU = 0, DSS_TUNE_SPLIT = 1, DSS_TUNE_GPU = 2 };

// The first six calls take each configuration twice; afterwards every 64th
// call and the one after it measure the two that are not in use.
static uint32_t tune_pick(const dss_hetero_state *tr)
{
    if (tr->tune_calls < 6u) return tr->tune_calls % 3u;
    uint32_t best = 0u;
    for (uint32_t c = 1u; c < 3u; c++) {
        if (tr->tune_ns[c] < tr->tune_ns[best]) best = c;
    }
    const uint32_t ph = tr->tune_calls & 63u;
    if (ph == 0u) return (best + 1u) % 3u;
    if (ph == 1u) return (best + 2u) % 3u;
    return best;
}

static void tune_record(dss_hetero_state *tr, uint32_t cfg, uint64_t ns)
{
    const double t = (double)ns;
    if (tr->tune_calls < 6u) {
        if (tr->tune_ns[cfg] <= 0.0 || t < tr->tune_ns[cfg]) tr->tune_ns[cfg] = t;
    } else {
        tr->tune_ns[cfg] = 0.5 * tr->tune_ns[cfg] + 0.5 * t;
    }
    tr->tune_calls++;
}

#define DSS_PLANS 8u

struct bm_gpu_dss {
    bm_dss_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    dss_gpu_cache *cache;
    BmDssScratch *sync_scratch;
    BmDssScratchPool *encode_pool;
    float user_split_frac;
    dss_hetero_state hetero[DSS_HOP_COUNT];
    pthread_mutex_t lock;
    pthread_mutex_t plan_lock;
    __strong BmDssPlan *plans[DSS_PLANS];
    uint64_t plan_use[DSS_PLANS];
    uint64_t plan_clock;
    uint8_t *stage;
    size_t stage_cap;
};

static pthread_mutex_t g_dss_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static dss_gpu_cache *lazy_cache_build(bm_gpu_dss *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    dss_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_dss_build_lock);
    if (c->cache == NULL) {
        dss_gpu_cache *built = get_or_build_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    dss_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_dss_build_lock);
    return out;
}

static dss_gpu_cache *lazy_cache_get(const bm_gpu_dss *ctx_in)
{
    return lazy_cache_build((bm_gpu_dss *)ctx_in, NULL, 0u);
}

bm_status bm_gpu_dss_create(void *device, void *queue, bm_dss_mode mode,
                            bm_gpu_dss **out, char *message, size_t message_size)
{
    if (out == NULL || (uint32_t)mode > (uint32_t)BM_DSS_HETERO) {
        set_msg(message, message_size, "invalid argument to bm_gpu_dss_create");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size, "command queue device mismatch");
            return BM_ERR_ARG;
        }
        if (dev == nil) dev = q != nil ? q.device : MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
        if (q == nil) q = [dev newCommandQueue];
        if (q == nil) {
            set_msg(message, message_size, "Metal refused a command queue");
            return BM_ERR_METAL;
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmDssScratch *sc = [[BmDssScratch alloc] init];
        BmDssScratchPool *pool = [[BmDssScratchPool alloc] init];
        if (ev == nil || sc == nil || pool == nil) {
            set_msg(message, message_size, "failed to allocate Metal scratch");
            return BM_ERR_METAL;
        }
        sc.doneEvent = [dev newSharedEvent];
        if (sc.doneEvent == nil) {
            set_msg(message, message_size, "failed to allocate a scratch event");
            return BM_ERR_METAL;
        }
        bm_gpu_dss *ctx = (bm_gpu_dss *)calloc(1u, sizeof *ctx);
        if (ctx == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        ctx->mode = mode;
        ctx->dev = dev;
        ctx->queue = q;
        ctx->event = ev;
        ctx->sync_scratch = sc;
        ctx->encode_pool = pool;
        pthread_mutex_init(&ctx->lock, NULL);
        pthread_mutex_init(&ctx->plan_lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_DSS_CPU && mode != BM_DSS_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_dss_free(ctx);
        return BM_ERR_METAL;
    }
        *out = ctx;
        return BM_OK;
    }
}

void bm_gpu_dss_free(bm_gpu_dss *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        pthread_mutex_destroy(&ctx->plan_lock);
        for (uint32_t i = 0u; i < DSS_PLANS; i++) ctx->plans[i] = nil;
        free(ctx->stage);
        ctx->encode_pool = nil;
        ctx->sync_scratch = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_dss_set_split(bm_gpu_dss *ctx, float gpu_frac)
{
    if (ctx == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f || gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    if (gpu_frac == 0.0f) memset(ctx->hetero, 0, sizeof ctx->hetero);
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

static BmDssPlan *get_plan(bm_gpu_dss *ctx, const bm_dss_symbolic *sym)
{
    uint64_t sz[12];
    bm_dss_sym_sizes(sym, sz);
    pthread_mutex_lock(&ctx->plan_lock);
    uint32_t victim = 0u;
    for (uint32_t i = 0u; i < DSS_PLANS; i++) {
        if (ctx->plans[i] != nil && ctx->plans[i]->uid == sz[0]) {
            ctx->plan_use[i] = ++ctx->plan_clock;
            BmDssPlan *hit = ctx->plans[i];
            pthread_mutex_unlock(&ctx->plan_lock);
            return hit;
        }
        if (ctx->plans[i] == nil) {
            victim = i;
            ctx->plan_use[i] = 0u;
        } else if (ctx->plans[victim] != nil && ctx->plan_use[i] < ctx->plan_use[victim]) {
            victim = i;
        }
    }
    BmDssPlan *pl = build_plan(ctx->dev, sym);
    if (pl != nil) {
        ctx->plans[victim] = pl;
        ctx->plan_use[victim] = ++ctx->plan_clock;
    }
    pthread_mutex_unlock(&ctx->plan_lock);
    return pl;
}

static bm_status wait_event_spin(bm_gpu_dss *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + DSS_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_dss *eng, id<MTLCommandBuffer> cb,
                                        double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return BM_ERR_GPU;
        const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
        *gpu_ns_out += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        return BM_OK;
    }
    const uint64_t sig = ++eng->signal;
    [cb encodeSignalEvent:eng->event value:sig];
    [cb commit];
    bm_status st = wait_event_spin(eng, sig);
    if (st == BM_OK && cb.status == MTLCommandBufferStatusError) return BM_ERR_GPU;
    return st;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * DSS_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = DSS_HETERO_RATE_WEIGHT * cur + (1.0 - DSS_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > DSS_HETERO_OH_CAP_NS) ns = DSS_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static int want_cal_wait(bm_gpu_dss *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    const dss_hetero_state *tr = &eng->hetero[op];
    return tr->key != key || tr->calls < DSS_HETERO_CAL_CALLS || tr->recal != 0u;
}

// GPU share of the next HETERO call. A calibrated share at or below zero
// means the CPU alone is faster: the call stays on the CPU except on every
// 64th call, which gives the GPU the smallest share to measure it again.
static double hetero_choose_frac(bm_gpu_dss *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    dss_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = init_frac;
        return init_frac;
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0 && total_work > 0.0) {
        const double num = total_work / tr->cpu_rate - tr->gpu_launch_ns;
        const double den = total_work * (1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate);
        double f = den > 0.0 ? num / den : init_frac;
        if (f <= 0.0) {
            if (tr->recal != 0u) {
                tr->gpu_frac = DSS_HETERO_MIN_FRAC;
                return DSS_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < DSS_HETERO_MIN_FRAC) f = DSS_HETERO_MIN_FRAC;
        if (f > DSS_HETERO_MAX_FRAC) f = DSS_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= DSS_HETERO_HYSTERESIS) tr->gpu_frac = f;
        return tr->gpu_frac;
    }
    return tr->gpu_frac > 0.0 ? tr->gpu_frac : init_frac;
}

// 1 when the calibrated time of the GPU's share alone is no shorter than
// the CPU's time for the whole call: the GPU's smallest share then only
// delays the call. Calls that recalibrate still give the GPU its share.
static int hetero_gpu_slower(const bm_gpu_dss *eng, int op, uint64_t key, double gpu_work,
                             double total_work)
{
    if (eng->user_split_frac > 0.0f) return 0;
    const dss_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key || tr->recal != 0u || tr->gpu_rate <= 0.0 || tr->cpu_rate <= 0.0) {
        return 0;
    }
    return tr->gpu_launch_ns + gpu_work / tr->gpu_rate >= total_work / tr->cpu_rate;
}

static uint64_t measure_gpu_launch_ns(id<MTLCommandBuffer> cb, uint64_t wall,
                                      uint64_t gns, uint64_t cpu_ns)
{
    if (wall > cpu_ns + 5000ull && wall > gns) return wall - gns;
    if (cb.GPUStartTime > cb.kernelStartTime && cb.kernelStartTime > 0.0) {
        const double d = (cb.GPUStartTime - cb.kernelStartTime) * 1e9;
        if (d > 0.0 && d < (double)DSS_HETERO_OH_CAP_NS) return (uint64_t)d;
    }
    return 25000ull;
}

static void hetero_record(bm_gpu_dss *eng, int op, uint64_t key, double gpu_work,
                          double cpu_work, uint64_t gpu_ns, uint64_t cpu_ns,
                          uint64_t launch_ns, int used_wait_ts)
{
    if (eng->user_split_frac > 0.0f) return;
    dss_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    if (used_wait_ts && gpu_ns > 0ull) {
        update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
        if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
    }
    tr->calls++;
    tr->recal = (tr->calls & 63u) == 0u ? 1u : 0u;
}

static void hetero_record_cpu_fallback(bm_gpu_dss *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return;
    dss_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    tr->calls++;
    tr->recal = (tr->calls & 63u) == 0u ? 1u : 0u;
}

static uint32_t dss_pcores(void)
{
    static uint32_t cached = 0u;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        int cores = 0;
        size_t sz = sizeof cores;
        if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
            cores <= 0) {
            cores = 8;
        }
        cached = (uint32_t)cores;
    });
    return cached;
}

static uint32_t choose_gpu_items(uint32_t total, double frac, uint64_t step,
                                 uint32_t min_cpu)
{
    if (step == 0ull) step = 1ull;
    if (frac <= 0.0 || (uint64_t)total < step + (uint64_t)min_cpu) return 0u;
    const uint64_t max_gpu = ((uint64_t)total - (uint64_t)min_cpu) / step * step;
    if (max_gpu < step) return 0u;
    const uint64_t raw = (uint64_t)llround((double)total * frac);
    uint64_t g = ((raw + step / 2ull) / step) * step;
    if (g < step) g = step;
    if (g > max_gpu) g = max_gpu;
    return (uint32_t)g;
}

// ---------------------------------------------------------------------------
// Encoding
// ---------------------------------------------------------------------------

typedef struct dss_fbufs {
    __unsafe_unretained id<MTLBuffer> vals;
    size_t voff;
    __unsafe_unretained id<MTLBuffer> fac;
    size_t foff;
    __unsafe_unretained id<MTLBuffer> piv;
    size_t poff;
    __unsafe_unretained id<MTLBuffer> det;
    size_t doff;
    __unsafe_unretained id<MTLBuffer> inert;
    size_t ioff;
    __unsafe_unretained id<MTLBuffer> sum;
    size_t soff;
} dss_fbufs;

typedef struct dss_sbufs {
    __unsafe_unretained id<MTLBuffer> fac;
    size_t foff;
    __unsafe_unretained id<MTLBuffer> piv;
    size_t poff;
    __unsafe_unretained id<MTLBuffer> vals;
    size_t voff;
    __unsafe_unretained id<MTLBuffer> b;
    size_t boff;
    __unsafe_unretained id<MTLBuffer> x;
    size_t xoff;
    __unsafe_unretained id<MTLBuffer> sum;
    size_t soff;
} dss_sbufs;

static int factor_scratch(BmDssScratch *sc, id<MTLDevice> dev, const BmDssPlan *pl,
                          uint32_t batch)
{
    const size_t B = batch;
    return ensure_buf(sc, dev, SC_UPD, B * (size_t)pl->sz[SZ_UPD] * 4u) &&
           ensure_buf(sc, dev, SC_LPIV,
                      pl->sz[SZ_KIND] != BM_DSS_KIND_SPD ? B * (size_t)pl->sz[SZ_N] * 4u : 64u) &&
           ensure_buf(sc, dev, SC_MST, B * 4u) &&
           ensure_buf(sc, dev, SC_MSTATS, B * 32u) && ensure_buf(sc, dev, SC_SUM, 16u) &&
           ensure_buf(sc, dev, SC_DUMMY, 64u);
}

static void fp_init(dss_fp *P, const BmDssPlan *pl, const bm_dss_factor_desc *d,
                    uint32_t batch)
{
    memset(P, 0, sizeof *P);
    P->nnz = (uint32_t)pl->sz[SZ_NNZ];
    P->factor_floats = (uint32_t)pl->sz[SZ_FF];
    P->upd_floats = (uint32_t)pl->sz[SZ_UPD];
    P->n = (uint32_t)pl->sz[SZ_N];
    P->kind = (uint32_t)pl->sz[SZ_KIND];
    P->shift = d->shift;
    P->tau = d->pivot_tau > 0.0f ? d->pivot_tau : 1.0f;
    P->flags = (d->flags & BM_DSS_FLAG_ALLOW_SINGULAR) != 0u ? 1u : 0u;
    P->piv_stride = (uint32_t)pl->sz[SZ_PIV];
    P->batch = batch;
}

// The factor schedule steps over items for batch matrices.
static void enc_factor_steps(id<MTLComputeCommandEncoder> enc, dss_gpu_cache *c,
                             const BmDssPlan *pl, const step_vec *sv,
                             id<MTLBuffer> items, BmDssScratch *sc, dss_fp *P,
                             const dss_fbufs *fb, uint32_t batch)
{
    int bound = -1;
    for (size_t i = 0u; i < sv->n; i++) {
        const dss_step *st = &sv->p[i];
        if ((int)st->kern != bound) {
            [enc setComputePipelineState:c->pso[st->kern]];
            [enc setBuffer:fb->fac offset:fb->foff atIndex:0];
            [enc setBuffer:items offset:0 atIndex:2];
            [enc setBuffer:pl->b_sni offset:0 atIndex:3];
            switch (st->kern) {
            case K_ZERO:
                [enc setBuffer:sc->_b[SC_UPD] offset:0 atIndex:1];
                break;
            case K_SCATTER:
                [enc setBuffer:fb->vals offset:fb->voff atIndex:1];
                [enc setBuffer:pl->b_asrc offset:0 atIndex:5];
                [enc setBuffer:pl->b_adst offset:0 atIndex:6];
                [enc setBuffer:sc->_b[SC_MST] offset:0 atIndex:7];
                break;
            case K_EXTADD:
                [enc setBuffer:sc->_b[SC_UPD] offset:0 atIndex:1];
                [enc setBuffer:pl->b_relmap offset:0 atIndex:5];
                break;
            case K_PANEL:
                [enc setBuffer:pl->b_pan offset:0 atIndex:5];
                [enc setBuffer:sc->_b[SC_LPIV] offset:0 atIndex:6];
                [enc setBuffer:sc->_b[SC_MST] offset:0 atIndex:7];
                break;
            default:
                [enc setBuffer:sc->_b[SC_UPD] offset:0 atIndex:1];
                [enc setBuffer:pl->b_pan offset:0 atIndex:5];
                [enc setBuffer:sc->_b[SC_LPIV] offset:0 atIndex:6];
                break;
            }
            bound = (int)st->kern;
        }
        P->q = st->q;
        P->item_off = st->off;
        [enc setBytes:P length:sizeof *P atIndex:4];
        const NSUInteger tg = st->kern == K_UPDATE ? DSS_UPD_TG : DSS_TG;
        [enc dispatchThreadgroups:MTLSizeMake(st->cnt, batch, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
}

static void enc_summary(id<MTLComputeCommandEncoder> enc, dss_gpu_cache *c,
                        id<MTLBuffer> stats, id<MTLBuffer> mst, id<MTLBuffer> out,
                        size_t out_off, uint32_t count, uint32_t per, uint32_t mode,
                        uint32_t stride)
{
    const uint32_t cfg[4] = {count, per, mode, stride};
    [enc setComputePipelineState:c->pso[K_SUMMARY]];
    [enc setBuffer:stats offset:0 atIndex:0];
    [enc setBuffer:mst offset:0 atIndex:1];
    [enc setBuffer:out offset:out_off atIndex:2];
    [enc setBytes:cfg length:sizeof cfg atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(DSS_TG, 1, 1)];
}

// One factorization of a batch on the GPU. sum (or the scratch summary when
// fb->sum is nil) receives {rms, peak, log|det| of matrix 0, status}.
static bm_status encode_factor(bm_gpu_dss *ctx, id<MTLCommandBuffer> cb, BmDssScratch *sc,
                               const BmDssPlan *pl, const bm_dss_factor_desc *d,
                               uint32_t batch, const dss_fbufs *fb)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (!factor_scratch(sc, ctx->dev, pl, batch)) return BM_ERR_MEMORY;
    dss_gpu_cache *c = lazy_cache_get(ctx);
    dss_fp P;
    fp_init(&P, pl, d, batch);
    P.outs = (fb->piv != nil ? 1u : 0u) | (fb->det != nil ? 2u : 0u) |
             (fb->inert != nil ? 4u : 0u);
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (blit == nil) return BM_ERR_METAL;
    [blit fillBuffer:sc->_b[SC_MST] range:NSMakeRange(0, (NSUInteger)batch * 4u) value:0];
    [blit endEncoding];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_factor_steps(enc, c, pl, &pl->steps, pl->b_items, sc, &P, fb, batch);
    id<MTLBuffer> dummy = sc->_b[SC_DUMMY];
    const uint32_t nsn = (uint32_t)pl->sz[SZ_NSN];
    [enc setComputePipelineState:c->pso[K_FINALIZE]];
    [enc setBuffer:fb->fac offset:fb->foff atIndex:0];
    [enc setBuffer:sc->_b[SC_LPIV] offset:0 atIndex:1];
    [enc setBuffer:pl->b_sni offset:0 atIndex:3];
    [enc setBytes:&P length:sizeof P atIndex:4];
    [enc setBuffer:fb->piv != nil ? fb->piv : dummy offset:fb->piv != nil ? fb->poff : 0 atIndex:5];
    [enc setBuffer:fb->det != nil ? fb->det : dummy offset:fb->det != nil ? fb->doff : 0 atIndex:6];
    [enc setBuffer:fb->inert != nil ? fb->inert : dummy
            offset:fb->inert != nil ? fb->ioff : 0
           atIndex:7];
    [enc setBuffer:sc->_b[SC_MSTATS] offset:0 atIndex:8];
    [enc setBytes:&nsn length:sizeof nsn atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(batch, 1, 1) threadsPerThreadgroup:MTLSizeMake(DSS_TG, 1, 1)];
    enc_summary(enc, c, sc->_b[SC_MSTATS], sc->_b[SC_MST],
                fb->sum != nil ? fb->sum : sc->_b[SC_SUM], fb->sum != nil ? fb->soff : 0u,
                batch, (uint32_t)pl->sz[SZ_N], 0u, 8u);
    [enc endEncoding];
    return BM_OK;
}

static void sp_init(dss_sp *P, const BmDssPlan *pl, uint32_t op, uint32_t K)
{
    memset(P, 0, sizeof *P);
    P->n = (uint32_t)pl->sz[SZ_N];
    P->K = K;
    P->factor_floats = (uint32_t)pl->sz[SZ_FF];
    P->uvf = (uint32_t)pl->sz[SZ_UVF];
    P->piv_stride = (uint32_t)pl->sz[SZ_PIV];
    P->kind = (uint32_t)pl->sz[SZ_KIND];
    P->op = op;
    P->kc = K < DSS_SOLVE_KC ? K : DSS_SOLVE_KC;
    P->nnz = (uint32_t)pl->sz[SZ_NNZ];
    P->full = op == DSS_OP_SOLVE ? 1u : 0u;
}

typedef struct dss_senc {
    id<MTLComputeCommandEncoder> enc;
    dss_gpu_cache *c;
    const BmDssPlan *pl;
    BmDssScratch *sc;
    const dss_sbufs *sb;
    dss_sp P;
    uint32_t batch;
    uint32_t K;
    uint32_t op;
    int unit_flag;
} dss_senc;

static MTLSize grid_cols(const dss_senc *E)
{
    const uint32_t n = (uint32_t)E->pl->sz[SZ_N];
    return MTLSizeMake((n + DSS_TG - 1u) / DSS_TG, (NSUInteger)E->batch * E->K, 1);
}

// dst[col][i] = src[col][perm[i]] (or src[col][i]) for every column.
static void enc_copy_in(dss_senc *E, id<MTLBuffer> src, size_t soff, id<MTLBuffer> dst,
                        uint32_t full)
{
    dss_sp P = E->P;
    P.full = full;
    [E->enc setComputePipelineState:E->c->pso[K_PERM_IN]];
    [E->enc setBuffer:src offset:soff atIndex:0];
    [E->enc setBuffer:dst offset:0 atIndex:1];
    [E->enc setBuffer:E->pl->b_perm offset:0 atIndex:2];
    [E->enc setBytes:&P length:sizeof P atIndex:4];
    [E->enc dispatchThreadgroups:grid_cols(E) threadsPerThreadgroup:MTLSizeMake(DSS_TG, 1, 1)];
}

static void enc_cols(dss_senc *E, uint32_t kern, id<MTLBuffer> y, id<MTLBuffer> x, size_t xoff)
{
    [E->enc setComputePipelineState:E->c->pso[kern]];
    [E->enc setBuffer:y offset:0 atIndex:0];
    [E->enc setBuffer:x offset:xoff atIndex:1];
    [E->enc setBuffer:E->pl->b_perm offset:0 atIndex:2];
    if (kern == K_AXPY) {
        [E->enc setBuffer:E->sc->_b[SC_MSTATS] offset:0 atIndex:3];
    }
    [E->enc setBytes:&E->P length:sizeof E->P atIndex:4];
    [E->enc dispatchThreadgroups:grid_cols(E) threadsPerThreadgroup:MTLSizeMake(DSS_TG, 1, 1)];
}

static void enc_swaps(dss_senc *E, id<MTLBuffer> y, uint32_t inverse)
{
    const BmDssPlan *pl = E->pl;
    [E->enc setComputePipelineState:E->c->pso[K_SWAPS]];
    [E->enc setBuffer:y offset:0 atIndex:1];
    [E->enc setBuffer:pl->b_sni offset:0 atIndex:3];
    [E->enc setBytes:&E->P length:sizeof E->P atIndex:4];
    [E->enc setBuffer:E->sb->piv offset:E->sb->poff atIndex:6];
    [E->enc setBytes:&inverse length:sizeof inverse atIndex:7];
    const uint32_t nkc = (E->K + E->P.kc - 1u) / E->P.kc;
    [E->enc dispatchThreadgroups:MTLSizeMake((NSUInteger)pl->sz[SZ_NSN], nkc, E->batch)
           threadsPerThreadgroup:MTLSizeMake(DSS_TG, 1, 1)];
}

// The triangular sweeps of op over the columns of y (elimination order).
static void enc_sweep(dss_senc *E, id<MTLBuffer> y, uint32_t op)
{
    const BmDssPlan *pl = E->pl;
    const uint32_t kind = (uint32_t)pl->sz[SZ_KIND];
    const uint32_t nlev = (uint32_t)pl->sz[SZ_NLEV];
    const uint32_t nkc = (E->K + E->P.kc - 1u) / E->P.kc;
    id<MTLComputeCommandEncoder> enc = E->enc;
    dss_sp P = E->P;
    P.op = op;
    if (op == DSS_OP_SOLVE || op == DSS_OP_L) {
        P.udiag = (kind != BM_DSS_KIND_SPD || E->unit_flag) ? 1u : 0u;
        [enc setComputePipelineState:E->c->pso[K_FWD]];
        [enc setBuffer:E->sb->fac offset:E->sb->foff atIndex:0];
        [enc setBuffer:y offset:0 atIndex:1];
        [enc setBuffer:pl->b_items offset:0 atIndex:2];
        [enc setBuffer:pl->b_sni offset:0 atIndex:3];
        [enc setBuffer:pl->b_pan offset:0 atIndex:5];
        [enc setBuffer:E->sb->piv offset:E->sb->poff atIndex:6];
        [enc setBuffer:pl->b_relmap offset:0 atIndex:7];
        [enc setBuffer:pl->b_child offset:0 atIndex:8];
        [enc setBuffer:E->sc->_b[SC_LPIV] offset:0 atIndex:9];
        for (uint32_t l = 0u; l < nlev; l++) {
            const uint32_t cnt = pl->lvl_ptr[l + 1u] - pl->lvl_ptr[l];
            P.item_off = pl->lvl_off + pl->lvl_ptr[l];
            [enc setBytes:&P length:sizeof P atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(cnt, nkc, E->batch)
                threadsPerThreadgroup:MTLSizeMake(DSS_TG, 1, 1)];
        }
    }
    if (op == DSS_OP_SOLVE || op == DSS_OP_LT || op == DSS_OP_U) {
        P.udiag = (kind == BM_DSS_KIND_SYM ||
                  (kind == BM_DSS_KIND_SPD && op == DSS_OP_LT && E->unit_flag) ||
                  (kind == BM_DSS_KIND_UNSYM && op == DSS_OP_U && E->unit_flag))
                     ? 1u
                     : 0u;
        [enc setComputePipelineState:E->c->pso[K_BWD]];
        [enc setBuffer:E->sb->fac offset:E->sb->foff atIndex:0];
        [enc setBuffer:y offset:0 atIndex:1];
        [enc setBuffer:pl->b_items offset:0 atIndex:2];
        [enc setBuffer:pl->b_sni offset:0 atIndex:3];
        [enc setBuffer:pl->b_pan offset:0 atIndex:5];
        [enc setBuffer:E->sb->piv offset:E->sb->poff atIndex:6];
        [enc setBuffer:pl->b_rows offset:0 atIndex:7];
        for (uint32_t l = nlev; l-- > 0u;) {
            const uint32_t cnt = pl->lvl_ptr[l + 1u] - pl->lvl_ptr[l];
            P.item_off = pl->lvl_off + pl->lvl_ptr[l];
            [enc setBytes:&P length:sizeof P atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(cnt, nkc, E->batch)
                threadsPerThreadgroup:MTLSizeMake(DSS_TG, 1, 1)];
        }
        if (op == DSS_OP_LT && kind == BM_DSS_KIND_SYM) enc_swaps(E, y, 0u);
    }
}

// r = b - T x for the triangle of op into r (pivoted space, no permutation).
static void enc_trmul(dss_senc *E, id<MTLBuffer> r)
{
    const BmDssPlan *pl = E->pl;
    const uint32_t kind = (uint32_t)pl->sz[SZ_KIND];
    const uint32_t nlev = (uint32_t)pl->sz[SZ_NLEV];
    const uint32_t nkc = (E->K + E->P.kc - 1u) / E->P.kc;
    const dss_sbufs *sb = E->sb;
    id<MTLComputeCommandEncoder> enc = E->enc;
    dss_sp P = E->P;
    P.op = E->op;
    if (E->op == DSS_OP_L) {
        P.udiag = (kind != BM_DSS_KIND_SPD || E->unit_flag) ? 1u : 0u;
    } else if (E->op == DSS_OP_U) {
        P.udiag = E->unit_flag ? 1u : 0u;
    } else {
        P.udiag = (kind == BM_DSS_KIND_SYM || E->unit_flag) ? 1u : 0u;
    }
    id<MTLBuffer> xp = sb->x;
    size_t xpo = sb->xoff;
    if (E->op != DSS_OP_L) {
        // x at the rows below each front in pre-interchange labels.
        xp = E->sc->_b[SC_XP];
        xpo = 0u;
        enc_copy_in(E, sb->x, sb->xoff, xp, 0u);
        if (E->op == DSS_OP_LT && kind == BM_DSS_KIND_SYM) enc_swaps(E, xp, 1u);
    }
    [enc setComputePipelineState:E->c->pso[K_TRMUL]];
    [enc setBuffer:sb->fac offset:sb->foff atIndex:0];
    [enc setBuffer:sb->x offset:sb->xoff atIndex:1];
    [enc setBuffer:pl->b_items offset:0 atIndex:2];
    [enc setBuffer:pl->b_sni offset:0 atIndex:3];
    [enc setBuffer:sb->b offset:sb->boff atIndex:5];
    [enc setBuffer:sb->piv offset:sb->poff atIndex:6];
    [enc setBuffer:pl->b_relmap offset:0 atIndex:7];
    [enc setBuffer:pl->b_child offset:0 atIndex:8];
    [enc setBuffer:E->sc->_b[SC_LPIV] offset:0 atIndex:9];
    [enc setBuffer:r offset:0 atIndex:10];
    [enc setBuffer:xp offset:xpo atIndex:11];
    [enc setBuffer:pl->b_rows offset:0 atIndex:12];
    if (E->op == DSS_OP_L) {
        for (uint32_t l = 0u; l < nlev; l++) {
            const uint32_t cnt = pl->lvl_ptr[l + 1u] - pl->lvl_ptr[l];
            P.item_off = pl->lvl_off + pl->lvl_ptr[l];
            [enc setBytes:&P length:sizeof P atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(cnt, nkc, E->batch)
                threadsPerThreadgroup:MTLSizeMake(DSS_TG, 1, 1)];
        }
    } else {
        P.item_off = pl->lvl_off;
        [enc setBytes:&P length:sizeof P atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)pl->sz[SZ_NSN], nkc, E->batch)
            threadsPerThreadgroup:MTLSizeMake(DSS_TG, 1, 1)];
    }
}

static int solve_scratch(BmDssScratch *sc, id<MTLDevice> dev, const BmDssPlan *pl,
                         uint32_t batch, uint32_t K, uint32_t op, uint32_t refine)
{
    const size_t cols = (size_t)batch * K;
    const size_t n = (size_t)pl->sz[SZ_N];
    return ensure_buf(sc, dev, SC_UPD, cols * n * 4u) &&
           ensure_buf(sc, dev, SC_LPIV, cols * (size_t)pl->sz[SZ_UVF] * 4u) &&
           ensure_buf(sc, dev, SC_XP,
                      (op == DSS_OP_LT || op == DSS_OP_U) && refine > 0u ? cols * n * 4u : 64u) &&
           ensure_buf(sc, dev, SC_MSTATS, cols * 16u) && ensure_buf(sc, dev, SC_SUM, 16u) &&
           ensure_buf(sc, dev, SC_DUMMY, 64u);
}

// A full solve (op DSS_OP_SOLVE) or one triangular solve of batch x K
// columns. sum (or the scratch summary) receives {rms, peak, worst
// residual, status}.
static bm_status encode_solve(bm_gpu_dss *ctx, id<MTLCommandBuffer> cb, BmDssScratch *sc,
                              const BmDssPlan *pl, uint32_t op, uint32_t flags,
                              uint32_t refine, uint32_t batch, uint32_t K,
                              const dss_sbufs *sb_in)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (!solve_scratch(sc, ctx->dev, pl, batch, K, op, refine)) return BM_ERR_MEMORY;
    dss_sbufs sb = *sb_in;
    if (sb.piv == nil) {
        sb.piv = sc->_b[SC_DUMMY];
        sb.poff = 0u;
    }
    if (sb.vals == nil) {
        sb.vals = sc->_b[SC_DUMMY];
        sb.voff = 0u;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    dss_senc E;
    E.enc = enc;
    E.c = lazy_cache_get(ctx);
    E.pl = pl;
    E.sc = sc;
    E.sb = &sb;
    E.batch = batch;
    E.K = K;
    E.op = op;
    E.unit_flag = (flags & BM_DSS_FLAG_UNIT_DIAG) != 0u;
    sp_init(&E.P, pl, op, K);
    const int full = op == DSS_OP_SOLVE;
    id<MTLBuffer> y = sc->_b[SC_UPD];
    enc_copy_in(&E, sb.b, sb.boff, y, full ? 1u : 0u);
    enc_sweep(&E, y, op);
    E.P.full = full ? 1u : 0u;
    enc_cols(&E, K_PERM_OUT, y, sb.x, sb.xoff);
    for (uint32_t it = 0u; it < refine; it++) {
        if (full) {
            [enc setComputePipelineState:E.c->pso[K_RESID]];
            [enc setBuffer:sb.vals offset:sb.voff atIndex:0];
            [enc setBuffer:sb.x offset:sb.xoff atIndex:1];
            [enc setBuffer:sb.b offset:sb.boff atIndex:2];
            [enc setBuffer:y offset:0 atIndex:3];
            [enc setBytes:&E.P length:sizeof E.P atIndex:4];
            [enc setBuffer:pl->b_fptr offset:0 atIndex:5];
            [enc setBuffer:pl->b_fcol offset:0 atIndex:6];
            [enc setBuffer:pl->b_fval offset:0 atIndex:7];
            [enc setBuffer:pl->b_iperm offset:0 atIndex:8];
            [enc setBuffer:sc->_b[SC_MSTATS] offset:0 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)batch * K, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(DSS_TG, 1, 1)];
        } else {
            enc_trmul(&E, y);
        }
        enc_sweep(&E, y, op);
        enc_cols(&E, K_AXPY, y, sb.x, sb.xoff);
    }
    uint32_t mode = 0u;
    if (refine > 0u && !full) {
        enc_trmul(&E, y);
        mode = 2u;
    } else if (refine > 0u) {
        mode = 1u;
    }
    [enc setComputePipelineState:E.c->pso[K_COLSTATS]];
    [enc setBuffer:sb.x offset:sb.xoff atIndex:0];
    [enc setBuffer:sb.b offset:sb.boff atIndex:1];
    [enc setBuffer:sb.vals offset:sb.voff atIndex:2];
    [enc setBuffer:y offset:0 atIndex:3];
    [enc setBytes:&E.P length:sizeof E.P atIndex:4];
    [enc setBuffer:pl->b_fptr offset:0 atIndex:5];
    [enc setBuffer:pl->b_fcol offset:0 atIndex:6];
    [enc setBuffer:pl->b_fval offset:0 atIndex:7];
    [enc setBuffer:sc->_b[SC_MSTATS] offset:0 atIndex:8];
    [enc setBytes:&mode length:sizeof mode atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)batch * K, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(DSS_TG, 1, 1)];
    enc_summary(enc, E.c, sc->_b[SC_MSTATS], sc->_b[SC_DUMMY],
                sb.sum != nil ? sb.sum : sc->_b[SC_SUM], sb.sum != nil ? sb.soff : 0u,
                batch * K, (uint32_t)pl->sz[SZ_N], 1u, 4u);
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Argument checks shared by the sync and encode entry points
// ---------------------------------------------------------------------------

typedef struct dss_fsizes {
    size_t vals, fac, piv, det, inert;
} dss_fsizes;

static bm_status check_factor_common(const bm_dss_symbolic *sym, const bm_dss_factor_desc *desc,
                                     const bm_dss_params *params, uint32_t kind,
                                     uint64_t sz[12], dss_fsizes *fs)
{
    if (sym == NULL) return BM_ERR_ARG;
    bm_status st = bm_dss_factor_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_dss_params_check(params);
    if (st != BM_OK) return st;
    bm_dss_sym_sizes(sym, sz);
    if (sz[SZ_KIND] != kind) return BM_ERR_ARG;
    if (kind != BM_DSS_KIND_SYM && (desc->flags & BM_DSS_FLAG_ALLOW_SINGULAR) != 0u) {
        return BM_ERR_ARG;
    }
    const double B = desc->batch;
    if (B * ((double)sz[SZ_FF] + (double)sz[SZ_NNZ]) * 4.0 > (double)DSS_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    fs->vals = (size_t)desc->batch * (size_t)sz[SZ_NNZ] * 4u;
    fs->fac = (size_t)desc->batch * (size_t)sz[SZ_FF] * 4u;
    fs->piv = (size_t)desc->batch * (size_t)sz[SZ_PIV] * 4u;
    fs->det = (size_t)desc->batch * 8u;
    fs->inert = (size_t)desc->batch * 12u;
    return BM_OK;
}

// GPU scratch of a factorization fits the memory cap.
static bm_status check_factor_gpu(const uint64_t sz[12], uint32_t batch)
{
    const double B = batch;
    const double bytes = B * ((double)sz[SZ_UPD] + (double)sz[SZ_FF] + (double)sz[SZ_NNZ] +
                              (double)sz[SZ_N]) * 4.0;
    if (bytes > (double)DSS_MAX_RAM_BYTES) return BM_ERR_RANGE;
    if (sz[SZ_UPD] > UINT32_MAX || sz[SZ_FF] > UINT32_MAX) return BM_ERR_RANGE;
    return BM_OK;
}

static bm_status check_solve_common(const bm_dss_symbolic *sym, uint32_t batch, uint32_t K,
                                    uint64_t sz[12])
{
    bm_dss_sym_sizes(sym, sz);
    const double cols = (double)batch * K;
    if (cols * (double)sz[SZ_N] * 8.0 + (double)batch * (double)sz[SZ_FF] * 4.0 >
        (double)DSS_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// GPU scratch of a solve fits the cap and the fronts fit the kernels.
static bm_status check_solve_gpu(const BmDssPlan *pl, uint32_t batch, uint32_t K)
{
    const double cols = (double)batch * K;
    const double bytes = cols * ((double)pl->sz[SZ_N] * 3.0 + (double)pl->sz[SZ_UVF]) * 4.0;
    if (bytes > (double)DSS_MAX_RAM_BYTES || cols * (double)pl->sz[SZ_UVF] > (double)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    if (pl->max_ns > DSS_GPU_MAX_NS) return BM_ERR_UNSUPPORTED;
    return BM_OK;
}

static bm_status check_cb_ctx(bm_gpu_dss *ctx, void *cb_ptr, id<MTLCommandBuffer> *out_cb)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
    *out_cb = cb;
    return BM_OK;
}

static void finish_encode_scratch(bm_gpu_dss *ctx, id<MTLCommandBuffer> cb, BmDssScratch *sc,
                                  bm_status st)
{
    if (st == BM_OK) {
        const uint64_t sig = sc.doneSig + 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        sc.doneSig = sig;
    }
    [ctx->encode_pool recycle:sc];
}

static uint32_t req_threads(const bm_dss_params *params)
{
    uint32_t t = (params == NULL || params->threads == 0u) ? dss_pcores() : params->threads;
    if (t > BM_DSS_MAX_THREADS) t = BM_DSS_MAX_THREADS;
    return t < 1u ? 1u : t;
}

static bm_dss_mode resolve_sync_mode(bm_dss_mode req, int any_priv, uint32_t batch, double work)
{
    if (req != BM_DSS_AUTO) return req;
    if (any_priv) return BM_DSS_GPU;
    if (batch >= 4u && work >= DSS_AUTO_HETERO_FLOPS) return BM_DSS_HETERO;
    if (work >= DSS_AUTO_GPU_FLOPS) return BM_DSS_GPU;
    return BM_DSS_CPU;
}

static double sym_factor_flops(const bm_dss_symbolic *sym)
{
    bm_dss_symbolic_info si;
    if (bm_dss_symbolic_get_info(sym, &si) != BM_OK) return 0.0;
    return si.factor_flops;
}

static double sym_solve_flops(const bm_dss_symbolic *sym)
{
    bm_dss_symbolic_info si;
    if (bm_dss_symbolic_get_info(sym, &si) != BM_OK) return 0.0;
    return si.solve_flops;
}

// ---------------------------------------------------------------------------
// Waiting on the GPU
// ---------------------------------------------------------------------------

static bm_status wait_hetero_gpu_locked(bm_gpu_dss *ctx, id<MTLCommandBuffer> cb, uint64_t sig,
                                        int use_wait_ts, uint64_t *gns_out)
{
    *gns_out = 0ull;
    if (use_wait_ts) {
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return BM_ERR_GPU;
        const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
        if (ge > gs && gs > 0.0) *gns_out = (uint64_t)((ge - gs) * 1e9);
        return BM_OK;
    }
    bm_status st = wait_event_spin(ctx, sig);
    if (st == BM_OK && cb.status == MTLCommandBufferStatusError) return BM_ERR_GPU;
    return st;
}

static uint8_t *ensure_stage(bm_gpu_dss *ctx, size_t bytes)
{
    if (bytes == 0u) bytes = 64u;
    if (ctx->stage != NULL && ctx->stage_cap >= bytes) return ctx->stage;
    size_t cap = ctx->stage_cap != 0u ? ctx->stage_cap : 4096u;
    while (cap < bytes) cap *= 2u;
    void *p = NULL;
    if (posix_memalign(&p, 128u, cap) != 0) return NULL;
    free(ctx->stage);
    ctx->stage = (uint8_t *)p;
    ctx->stage_cap = cap;
    return ctx->stage;
}

// ---------------------------------------------------------------------------
// Factorizations
// ---------------------------------------------------------------------------

static bm_status cpu_factor_call(uint32_t kind, const bm_dss_symbolic *sym,
                                 const bm_dss_factor_desc *desc, id<MTLBuffer> vals,
                                 id<MTLBuffer> fac, id<MTLBuffer> piv, id<MTLBuffer> det,
                                 id<MTLBuffer> inert, const bm_dss_params *params,
                                 bm_dss_info *info)
{
    const float *v = (const float *)vals.contents;
    float *f = (float *)fac.contents;
    float *dt = det != nil ? (float *)det.contents : NULL;
    if (kind == BM_DSS_KIND_SPD) return bm_cpu_dss_chol_factor_f32(sym, desc, v, f, dt, params, info);
    int32_t *pv = (int32_t *)piv.contents;
    if (kind == BM_DSS_KIND_SYM) {
        return bm_cpu_dss_ldlt_factor_f32(sym, desc, v, f, pv, dt,
                                          inert != nil ? (uint32_t *)inert.contents : NULL,
                                          params, info);
    }
    return bm_cpu_dss_lu_factor_f32(sym, desc, v, f, pv, dt, params, info);
}

// Status and info of a finished GPU factorization from the scratch.
static bm_status factor_result(BmDssScratch *sc, uint32_t batch, double gpu_ns,
                               bm_dss_info *info)
{
    const float *sum = (const float *)sc->_b[SC_SUM].contents;
    const float *ms = (const float *)sc->_b[SC_MSTATS].contents;
    if (info != NULL) {
        info->gpu_items = batch;
        info->cpu_items = 0u;
        info->output_rms = sum[0];
        info->output_peak = sum[1];
        info->aux_value = sum[2];
        info->gpu_ns = gpu_ns;
        info->n_pos = (uint32_t)ms[4];
        info->n_neg = (uint32_t)ms[5];
        info->n_zero = (uint32_t)ms[6];
    }
    return summary_status(sum[3]);
}

// Paths from every front to the roots that hold one of the CPU's subtrees
// wait for the CPU; the other GPU fronts run beside it.
static int build_split(BmDssPlan *pl, id<MTLDevice> dev, double frac)
{
    const uint32_t nsn = (uint32_t)pl->sz[SZ_NSN];
    uint8_t *mask = pl->split_mask;
    if (mask == NULL) {
        mask = (uint8_t *)malloc((size_t)nsn + 1u);
        if (mask == NULL) return 0;
        pl->split_mask = mask;
    }
    uint32_t *front = (uint32_t *)malloc(((size_t)nsn + 1u) * sizeof(uint32_t));
    uint8_t *cls = (uint8_t *)calloc((size_t)nsn + 1u, 1u);  // 0 own GPU, 1 CPU, 2 waits
    if (front == NULL || cls == NULL) {
        free(front);
        free(cls);
        return 0;
    }
    // Frontier of subtrees: open the biggest until there are enough pieces.
    uint32_t nfr = 0u;
    double total = 0.0;
    for (uint32_t s = 0u; s < nsn; s++) {
        if (pl->sni[(size_t)s * SNI_FIELDS + SNI_PARENT] == DSS_NONE) {
            front[nfr++] = s;
            total += pl->sub_flops[s];
        }
    }
    const uint32_t want = 4u * dss_pcores();
    for (uint32_t guard = 0u; guard < 4096u && nfr < want; guard++) {
        uint32_t best = DSS_NONE;
        for (uint32_t i = 0u; i < nfr; i++) {
            const uint32_t s = front[i];
            if (pl->sni[(size_t)s * SNI_FIELDS + SNI_NCHILD] == 0u) continue;
            if (best == DSS_NONE || pl->sub_flops[s] > pl->sub_flops[front[best]]) best = i;
        }
        if (best == DSS_NONE) break;
        const uint32_t s = front[best];
        const uint32_t *I = pl->sni + (size_t)s * SNI_FIELDS;
        front[best] = front[--nfr];
        for (uint32_t c = 0u; c < I[SNI_NCHILD]; c++) front[nfr++] = pl->child[I[SNI_CHILD] + c];
    }
    // Largest first: a subtree goes to the CPU while it stays under its share.
    for (uint32_t i = 1u; i < nfr; i++) {
        const uint32_t v = front[i];
        uint32_t j = i;
        while (j > 0u && pl->sub_flops[front[j - 1u]] < pl->sub_flops[v]) {
            front[j] = front[j - 1u];
            j--;
        }
        front[j] = v;
    }
    double below = 0.0;
    for (uint32_t i = 0u; i < nfr; i++) below += pl->sub_flops[front[i]];
    const double target = (1.0 - frac) * below;
    double cpu = 0.0;
    memset(mask, 0, nsn);
    for (uint32_t i = 0u; i < nfr; i++) {
        const uint32_t r = front[i];
        if (cpu + pl->sub_flops[r] > target) continue;
        cpu += pl->sub_flops[r];
        mask[r] = 1u;
    }
    // Postorder: a subtree's fronts precede its root.
    for (uint32_t s = nsn; s-- > 0u;) {
        const uint32_t p = pl->sni[(size_t)s * SNI_FIELDS + SNI_PARENT];
        if (p != DSS_NONE && mask[p] != 0u) mask[s] = 1u;
    }
    for (uint32_t s = 0u; s < nsn; s++) {
        if (mask[s] != 0u) cls[s] = 1u;
    }
    for (uint32_t s = 0u; s < nsn; s++) {
        if (cls[s] != 1u) continue;
        uint32_t p = pl->sni[(size_t)s * SNI_FIELDS + SNI_PARENT];
        while (p != DSS_NONE && cls[p] == 0u) {
            cls[p] = 2u;
            p = pl->sni[(size_t)p * SNI_FIELDS + SNI_PARENT];
        }
    }
    uint8_t *keep = (uint8_t *)malloc((size_t)nsn + 1u);
    u32vec it = {NULL, 0u, 0u};
    int ok = keep != NULL;
    pl->split_steps[0].n = 0u;
    pl->split_steps[1].n = 0u;
    pl->split_gpu_flops = 0.0;
    pl->split_cpu_flops = cpu;
    for (uint32_t g = 0u; ok && g < 2u; g++) {
        for (uint32_t s = 0u; s < nsn; s++) keep[s] = cls[s] == (g == 0u ? 0u : 2u);
        ok = build_steps(pl, keep, &it, &pl->split_steps[g]);
    }
    for (uint32_t s = 0u; s < nsn; s++) {
        if (cls[s] != 1u) pl->split_gpu_flops += pl->own_flops[s];
    }
    if (ok && it.n > UINT32_MAX) ok = 0;
    if (ok) {
        pl->split_items = nil;
        pl->split_items = upload_u32(dev, it.p, it.n);
        ok = pl->split_items != nil;
    }
    (void)total;
    free(it.p);
    free(keep);
    free(front);
    free(cls);
    return ok;
}

// The GPU alone.
static bm_status gpu_only_factor(bm_gpu_dss *ctx, BmDssPlan *pl,
                                 const bm_dss_factor_desc *desc, const dss_fbufs *fb,
                                 bm_dss_info *info)
{
    BmDssScratch *sc = ctx->sync_scratch;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) return BM_ERR_METAL;
    dss_fbufs g = *fb;
    g.sum = nil;
    bm_status st = encode_factor(ctx, cb, sc, pl, desc, desc->batch, &g);
    if (st != BM_OK) return st;
    double gns = 0.0;
    st = commit_and_wait_locked(ctx, cb, info != NULL ? &gns : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) memset(info, 0, sizeof *info);
    return factor_result(sc, desc->batch, gns, info);
}

// One matrix: the CPU takes whole subtrees, the GPU the rest.
static bm_status split_factor_one(bm_gpu_dss *ctx, const bm_dss_symbolic *sym,
                                  BmDssPlan *pl, uint32_t kind,
                                  const bm_dss_factor_desc *desc, const dss_fbufs *fb,
                                  const bm_dss_params *params, bm_dss_info *info,
                                  double frac, uint64_t key, int use_wait_ts)
{
    const uint32_t threads = req_threads(params);
    float *fac = (float *)fb->fac.contents;
    int32_t *piv = fb->piv != nil ? (int32_t *)fb->piv.contents : NULL;
    const uint32_t n = (uint32_t)pl->sz[SZ_N];
    BmDssScratch *sc = ctx->sync_scratch;
    if (frac <= 0.0) {
        hetero_record_cpu_fallback(ctx, DSS_HOP_FACTOR, key);
        return cpu_factor_call(kind, sym, desc, fb->vals, fb->fac, fb->piv, fb->det, fb->inert,
                               params, info);
    }
    const uint64_t skey = (uint64_t)llround(frac * 1000.0) + 1u;
    if (pl->split_key != skey) {
        pl->split_key = 0u;
        if (!build_split(pl, ctx->dev, frac)) return BM_ERR_MEMORY;
        pl->split_key = skey;
    }
    if (pl->split_cpu_flops <= 0.0) {
        // Nothing small enough for the CPU: the GPU alone.
        const bm_status st = gpu_only_factor(ctx, pl, desc, fb, info);
        if (st == BM_OK) hetero_record_cpu_fallback(ctx, DSS_HOP_FACTOR, key);
        return st;
    }
    if (!factor_scratch(sc, ctx->dev, pl, 1u)) return BM_ERR_MEMORY;
    uint32_t *clp = NULL;
    if (kind != BM_DSS_KIND_SPD) {
        clp = (uint32_t *)ensure_stage(ctx, (size_t)n * 4u);
        if (clp == NULL) return BM_ERR_MEMORY;
    }
    dss_fp P;
    fp_init(&P, pl, desc, 1u);
    id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
    if (cb1 == nil) return BM_ERR_METAL;
    id<MTLBlitCommandEncoder> blit = [cb1 blitCommandEncoder];
    if (blit == nil) return BM_ERR_METAL;
    [blit fillBuffer:sc->_b[SC_MST] range:NSMakeRange(0, 4u) value:0];
    [blit endEncoding];
    if (pl->split_steps[0].n > 0u) {
        id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        enc_factor_steps(enc, lazy_cache_get(ctx), pl, &pl->split_steps[0], pl->split_items, sc, &P, fb,
                         1u);
        [enc endEncoding];
    }
    [cb1 commit];
    const uint64_t t0 = bm_cpu_now_ns();
    uint32_t cflag = 0u;
    const bm_status cpu_err = bm_dss_cpu_factor_subtrees(
        sym, kind, desc, pl->split_mask, (const float *)fb->vals.contents, fac,
        (float *)sc->_b[SC_UPD].contents, clp, threads, &cflag);
    const uint64_t t_cpu = bm_cpu_now_ns() - t0;
    if (cpu_err != BM_OK) {
        [cb1 waitUntilCompleted];
        return cpu_err;
    }
    id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
    if (cb2 == nil) {
        [cb1 waitUntilCompleted];
        return BM_ERR_METAL;
    }
    if (pl->split_steps[1].n > 0u) {
        id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
        if (enc == nil) {
            [cb1 waitUntilCompleted];
            return BM_ERR_METAL;
        }
        enc_factor_steps(enc, lazy_cache_get(ctx), pl, &pl->split_steps[1], pl->split_items, sc, &P, fb,
                         1u);
        [enc endEncoding];
    }
    [cb2 commit];
    [cb2 waitUntilCompleted];
    [cb1 waitUntilCompleted];
    const uint64_t t_wall = bm_cpu_now_ns() - t0;
    if (cb1.status != MTLCommandBufferStatusCompleted ||
        cb2.status != MTLCommandBufferStatusCompleted) {
        return BM_ERR_GPU;
    }
    uint64_t gns = 0ull;
    const id<MTLCommandBuffer> cbs[2] = {cb1, cb2};
    for (int i = 0; i < 2; i++) {
        const CFTimeInterval gs = cbs[i].GPUStartTime, ge = cbs[i].GPUEndTime;
        if (ge > gs && gs > 0.0) gns += (uint64_t)((ge - gs) * 1e9);
    }
    if (piv != NULL) {
        const uint32_t *glp = (const uint32_t *)sc->_b[SC_LPIV].contents;
        for (uint32_t s = 0u; s < (uint32_t)pl->sz[SZ_NSN]; s++) {
            const uint32_t *I = pl->sni + (size_t)s * SNI_FIELDS;
            const uint32_t s0 = I[SNI_C0], ns = I[SNI_NS];
            const uint32_t *lp = pl->split_mask[s] != 0u ? clp : glp;
            for (uint32_t j = s0; j < s0 + ns; j++) {
                if (kind == BM_DSS_KIND_SYM && (lp[j] & DSS_PIV_TWO) != 0u) {
                    const int32_t code = -(int32_t)(s0 + lp[j + 1u]) - 1;
                    piv[j] = code;
                    piv[j + 1u] = code;
                    j++;
                } else {
                    piv[j] = (int32_t)(s0 + lp[j]);
                }
            }
        }
        for (uint64_t j = pl->sz[SZ_N]; j < pl->sz[SZ_PIV]; j++) piv[j] = 0;
    }
    const uint32_t gflag = *(const uint32_t *)sc->_b[SC_MST].contents;
    const bm_status err = flags_status(gflag | cflag);
    if (err == BM_OK) {
        const uint64_t lns = use_wait_ts ? measure_gpu_launch_ns(cb2, t_wall, gns, t_cpu) : 0ull;
        hetero_record(ctx, DSS_HOP_FACTOR, key, pl->split_gpu_flops, pl->split_cpu_flops, gns,
                      t_cpu, lns, 1);
    }
    if (info != NULL) memset(info, 0, sizeof *info);
    bm_dss_cpu_factor_stats(sym, kind, 1u, fac, piv,
                            fb->det != nil ? (float *)fb->det.contents : NULL,
                            fb->inert != nil ? (uint32_t *)fb->inert.contents : NULL, info);
    if (info != NULL) {
        info->gpu_items = 1u;
        info->cpu_items = 1u;
        info->gpu_ns = (double)gns;
    }
    return err;
}

// A batch: the first gpu_b matrices on the GPU and the rest on the CPU, at
// the same time.
static bm_status hetero_factor_batch(bm_gpu_dss *ctx, const bm_dss_symbolic *sym,
                                     BmDssPlan *pl, uint32_t kind,
                                     const bm_dss_factor_desc *desc, const dss_fbufs *fb,
                                     const bm_dss_params *params, bm_dss_info *info,
                                     double frac, uint64_t key, int use_wait_ts)
{
    const uint32_t B = desc->batch;
    const double flops = sym_factor_flops(sym);
    const uint32_t threads = req_threads(params);
    float *fac = (float *)fb->fac.contents;
    int32_t *piv = fb->piv != nil ? (int32_t *)fb->piv.contents : NULL;
    const size_t ff = (size_t)pl->sz[SZ_FF], pivs = (size_t)pl->sz[SZ_PIV];
    const size_t nnz = (size_t)pl->sz[SZ_NNZ];
    BmDssScratch *sc = ctx->sync_scratch;
    const uint32_t gpu_b = choose_gpu_items(B, frac, 1u, 1u);
    if (gpu_b == 0u) {
        if (frac <= 0.0) hetero_record_cpu_fallback(ctx, DSS_HOP_FACTOR, key);
        return cpu_factor_call(kind, sym, desc, fb->vals, fb->fac, fb->piv, fb->det,
                               fb->inert, params, info);
    }
    const uint32_t cpu_b = B - gpu_b;
    uint32_t *mst = (uint32_t *)ensure_stage(
        ctx, (size_t)cpu_b * 4u + (piv != NULL ? (size_t)cpu_b * pivs * 4u : 0u) + 128u);
    if (mst == NULL) return BM_ERR_MEMORY;
    int32_t *cpiv = piv != NULL ? (int32_t *)(mst + ((cpu_b + 31u) & ~31u)) : NULL;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) return BM_ERR_METAL;
    dss_fbufs g = *fb;
    g.det = nil;
    g.inert = nil;
    g.sum = nil;
    bm_status st = encode_factor(ctx, cb, sc, pl, desc, gpu_b, &g);
    if (st != BM_OK) return st;
    uint64_t sig = 0ull;
    if (!use_wait_ts) {
        sig = ++ctx->signal;
        [cb encodeSignalEvent:ctx->event value:sig];
    }
    [cb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    bm_dss_factor_desc cd = *desc;
    cd.batch = cpu_b;
    const bm_status cpu_err = bm_dss_cpu_factor_range(
        sym, kind, &cd, 0u, cpu_b, (const float *)fb->vals.contents + (size_t)gpu_b * nnz,
        fac + (size_t)gpu_b * ff, cpiv, threads, mst);
    const uint64_t t_cpu = bm_cpu_now_ns() - t0;
    uint64_t gns = 0ull;
    st = wait_hetero_gpu_locked(ctx, cb, sig, use_wait_ts, &gns);
    const uint64_t t_wall = bm_cpu_now_ns() - t0;
    if (st != BM_OK) return st;
    if (cpu_err != BM_OK) return cpu_err;
    if (cpiv != NULL) memcpy(piv + (size_t)gpu_b * pivs, cpiv, (size_t)cpu_b * pivs * 4u);
    uint32_t flags = 0u;
    for (uint32_t b = 0u; b < cpu_b; b++) flags |= mst[b];
    const float *sum = (const float *)sc->_b[SC_SUM].contents;
    const bm_status err = merge_err(summary_status(sum[3]), flags_status(flags));
    const uint64_t lns = use_wait_ts ? measure_gpu_launch_ns(cb, t_wall, gns, t_cpu) : 0ull;
    if (err == BM_OK) {
        hetero_record(ctx, DSS_HOP_FACTOR, key, flops * gpu_b, flops * cpu_b, gns, t_cpu,
                      lns, use_wait_ts);
    }
    if (info != NULL) memset(info, 0, sizeof *info);
    bm_dss_cpu_factor_stats(sym, kind, B, fac, piv,
                            fb->det != nil ? (float *)fb->det.contents : NULL,
                            fb->inert != nil ? (uint32_t *)fb->inert.contents : NULL, info);
    if (info != NULL) {
        info->gpu_items = gpu_b;
        info->cpu_items = cpu_b;
        info->gpu_ns = (double)gns;
    }
    return err;
}

static bm_status hetero_factor_locked(bm_gpu_dss *ctx, const bm_dss_symbolic *sym,
                                      BmDssPlan *pl, uint32_t kind,
                                      const bm_dss_factor_desc *desc, const dss_fbufs *fb,
                                      const bm_dss_params *params, bm_dss_info *info)
{
    const uint32_t B = desc->batch;
    const double flops = sym_factor_flops(sym);
    const double work = flops * B;
    const uint64_t key = mix_key(pl->uid, B, kind | 0x100u, B >= 2u ? 1u : 2u);
    const double frac = hetero_choose_frac(ctx, DSS_HOP_FACTOR, key, work, B >= 2u ? 0.5 : 0.35);
    const int cal_wait = want_cal_wait(ctx, DSS_HOP_FACTOR, key);
    const int use_wait_ts = (info != NULL || cal_wait) ? 1 : 0;
    if (ctx->user_split_frac > 0.0f) {
        if (B >= 2u) {
            return hetero_factor_batch(ctx, sym, pl, kind, desc, fb, params, info, frac, key,
                                       use_wait_ts);
        }
        return split_factor_one(ctx, sym, pl, kind, desc, fb, params, info, frac, key,
                                use_wait_ts);
    }
    if (frac <= 0.0) hetero_record_cpu_fallback(ctx, DSS_HOP_FACTOR, key);
    // The GPU's time hardly follows its share: a tree level costs it about
    // as much for one matrix as for many, and one matrix splits only by
    // whole subtrees. Time the CPU alone, the split and the GPU alone, and
    // run the fastest.
    dss_hetero_state *tr = &ctx->hetero[DSS_HOP_FACTOR];
    const uint32_t cfg = tune_pick(tr);
    const double sf = frac > 0.0 ? frac : DSS_HETERO_MIN_FRAC;
    const uint64_t w0 = bm_cpu_now_ns();
    bm_status st;
    if (cfg == DSS_TUNE_CPU) {
        st = cpu_factor_call(kind, sym, desc, fb->vals, fb->fac, fb->piv, fb->det, fb->inert,
                             params, info);
    } else if (cfg == DSS_TUNE_GPU) {
        st = gpu_only_factor(ctx, pl, desc, fb, info);
    } else if (B >= 2u) {
        st = hetero_factor_batch(ctx, sym, pl, kind, desc, fb, params, info, sf, key,
                                 use_wait_ts);
    } else {
        st = split_factor_one(ctx, sym, pl, kind, desc, fb, params, info, sf, key, use_wait_ts);
    }
    if (st == BM_OK) tune_record(tr, cfg, bm_cpu_now_ns() - w0);
    return st;
}

static bm_status gpu_factor(bm_gpu_dss *ctx, const bm_dss_symbolic *sym, uint32_t kind,
                            const bm_dss_factor_desc *desc, void *values_buf, void *factor_buf,
                            void *piv_buf, void *det_buf, void *inert_buf,
                            const bm_dss_params *params, bm_dss_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL) return BM_ERR_ARG;
    uint64_t sz[12];
    dss_fsizes fs;
    bm_status st = check_factor_common(sym, desc, params, kind, sz, &fs);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> vals = (__bridge id<MTLBuffer>)values_buf;
        id<MTLBuffer> fac = (__bridge id<MTLBuffer>)factor_buf;
        id<MTLBuffer> piv = (__bridge id<MTLBuffer>)piv_buf;
        id<MTLBuffer> det = (__bridge id<MTLBuffer>)det_buf;
        id<MTLBuffer> inert = (__bridge id<MTLBuffer>)inert_buf;
        if (kind == BM_DSS_KIND_SPD) piv = nil;
        if (kind != BM_DSS_KIND_SYM) inert = nil;
        if (vals == nil || fac == nil || (kind != BM_DSS_KIND_SPD && piv == nil)) return BM_ERR_ARG;
        if (!check_range4(vals, 0u, fs.vals) || !check_range4(fac, 0u, fs.fac)) return BM_ERR_ARG;
        if (piv != nil && !check_range4(piv, 0u, fs.piv)) return BM_ERR_ARG;
        if (det != nil && !check_range4(det, 0u, fs.det)) return BM_ERR_ARG;
        if (inert != nil && !check_range4(inert, 0u, fs.inert)) return BM_ERR_ARG;
        const dss_mtl_range outs[4] = {{fac, 0u, fs.fac},
                                       {piv, 0u, piv != nil ? fs.piv : 0u},
                                       {det, 0u, det != nil ? fs.det : 0u},
                                       {inert, 0u, inert != nil ? fs.inert : 0u}};
        const dss_mtl_range ins[1] = {{vals, 0u, fs.vals}};
        if (check_mtl_overlaps(outs, 4u, ins, 1u)) return BM_ERR_ARG;
        const int any_priv = is_private_buf(vals) || is_private_buf(fac) || is_private_buf(piv) ||
                             is_private_buf(det) || is_private_buf(inert);
        if ((ctx->mode == BM_DSS_CPU || ctx->mode == BM_DSS_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const double work = sym_factor_flops(sym) * desc->batch;
        const bm_dss_mode exec = resolve_sync_mode(ctx->mode, any_priv, desc->batch, work);
        if (exec != BM_DSS_CPU) {
            st = check_factor_gpu(sz, desc->batch);
            if (st != BM_OK) {
                if (any_priv || exec == BM_DSS_GPU) return st;
            }
        }
        if (exec == BM_DSS_CPU || st != BM_OK) {
            return cpu_factor_call(kind, sym, desc, vals, fac, piv, det, inert, params, info);
        }
        BmDssPlan *pl = get_plan(ctx, sym);
        if (pl == nil) return BM_ERR_MEMORY;
        dss_fbufs fb = {vals, 0u, fac, 0u, piv, 0u, det, 0u, inert, 0u, nil, 0u};
        pthread_mutex_lock(&ctx->lock);
        if (exec == BM_DSS_HETERO) {
            st = hetero_factor_locked(ctx, sym, pl, kind, desc, &fb, params, info);
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_factor(ctx, cb, ctx->sync_scratch, pl, desc, desc->batch, &fb);
        double gns = 0.0;
        if (st == BM_OK) st = commit_and_wait_locked(ctx, cb, info != NULL ? &gns : NULL);
        if (st == BM_OK) st = factor_result(ctx->sync_scratch, desc->batch, gns, info);
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_dss_chol_factor_f32(bm_gpu_dss *ctx, const bm_dss_symbolic *sym,
                                     const bm_dss_factor_desc *desc, void *values_buf,
                                     void *factor_buf, void *det_out_buf,
                                     const bm_dss_params *params, bm_dss_info *info)
{
    return gpu_factor(ctx, sym, BM_DSS_KIND_SPD, desc, values_buf, factor_buf, NULL, det_out_buf,
                      NULL, params, info);
}

bm_status bm_gpu_dss_ldlt_factor_f32(bm_gpu_dss *ctx, const bm_dss_symbolic *sym,
                                     const bm_dss_factor_desc *desc, void *values_buf,
                                     void *factor_buf, void *piv_buf, void *det_out_buf,
                                     void *inertia_out_buf, const bm_dss_params *params,
                                     bm_dss_info *info)
{
    return gpu_factor(ctx, sym, BM_DSS_KIND_SYM, desc, values_buf, factor_buf, piv_buf,
                      det_out_buf, inertia_out_buf, params, info);
}

bm_status bm_gpu_dss_lu_factor_f32(bm_gpu_dss *ctx, const bm_dss_symbolic *sym,
                                   const bm_dss_factor_desc *desc, void *values_buf,
                                   void *factor_buf, void *piv_buf, void *det_out_buf,
                                   const bm_dss_params *params, bm_dss_info *info)
{
    return gpu_factor(ctx, sym, BM_DSS_KIND_UNSYM, desc, values_buf, factor_buf, piv_buf,
                      det_out_buf, NULL, params, info);
}

static bm_status encode_factor_api(bm_gpu_dss *ctx, void *cb_ptr, const bm_dss_symbolic *sym,
                                   uint32_t kind, const bm_dss_factor_desc *desc,
                                   void *values_buf, size_t values_off, void *factor_buf,
                                   size_t factor_off, void *piv_buf, size_t piv_off,
                                   void *det_buf, size_t det_off, void *inert_buf,
                                   size_t inert_off, void *summary_buf, size_t summary_off,
                                   const bm_dss_params *params)
{
    @autoreleasepool {
        id<MTLCommandBuffer> cb = nil;
        bm_status st = check_cb_ctx(ctx, cb_ptr, &cb);
        if (st != BM_OK) return st;
        uint64_t sz[12];
        dss_fsizes fs;
        st = check_factor_common(sym, desc, params, kind, sz, &fs);
        if (st != BM_OK) return st;
        id<MTLBuffer> vals = (__bridge id<MTLBuffer>)values_buf;
        id<MTLBuffer> fac = (__bridge id<MTLBuffer>)factor_buf;
        id<MTLBuffer> piv = kind != BM_DSS_KIND_SPD ? (__bridge id<MTLBuffer>)piv_buf : nil;
        id<MTLBuffer> det = (__bridge id<MTLBuffer>)det_buf;
        id<MTLBuffer> inert = kind == BM_DSS_KIND_SYM ? (__bridge id<MTLBuffer>)inert_buf : nil;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)summary_buf;
        if (vals == nil || fac == nil || (kind != BM_DSS_KIND_SPD && piv == nil)) return BM_ERR_ARG;
        if (!check_range4(vals, values_off, fs.vals) || !check_range4(fac, factor_off, fs.fac)) {
            return BM_ERR_ARG;
        }
        if (piv != nil && !check_range4(piv, piv_off, fs.piv)) return BM_ERR_ARG;
        if (det != nil && !check_range4(det, det_off, fs.det)) return BM_ERR_ARG;
        if (inert != nil && !check_range4(inert, inert_off, fs.inert)) return BM_ERR_ARG;
        if (sm != nil && !check_range4(sm, summary_off, 16u)) return BM_ERR_ARG;
        const dss_mtl_range outs[5] = {{fac, factor_off, fs.fac},
                                       {piv, piv_off, piv != nil ? fs.piv : 0u},
                                       {det, det_off, det != nil ? fs.det : 0u},
                                       {inert, inert_off, inert != nil ? fs.inert : 0u},
                                       {sm, summary_off, sm != nil ? 16u : 0u}};
        const dss_mtl_range ins[1] = {{vals, values_off, fs.vals}};
        if (check_mtl_overlaps(outs, 5u, ins, 1u)) return BM_ERR_ARG;
        st = check_factor_gpu(sz, desc->batch);
        if (st != BM_OK) return st;
        BmDssPlan *pl = get_plan(ctx, sym);
        if (pl == nil) return BM_ERR_MEMORY;
        BmDssScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        const dss_fbufs fb = {vals, values_off, fac, factor_off, piv, piv_off, det, det_off,
                              inert, inert_off, sm, summary_off};
        st = encode_factor(ctx, cb, sc, pl, desc, desc->batch, &fb);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_dss_chol_factor_f32_encode(bm_gpu_dss *ctx, void *cb, const bm_dss_symbolic *sym,
                                            const bm_dss_factor_desc *desc, void *values_buf,
                                            size_t values_off, void *factor_buf,
                                            size_t factor_off, void *det_out_buf,
                                            size_t det_out_off, void *summary_buf,
                                            size_t summary_off, const bm_dss_params *params)
{
    return encode_factor_api(ctx, cb, sym, BM_DSS_KIND_SPD, desc, values_buf, values_off,
                             factor_buf, factor_off, NULL, 0u, det_out_buf, det_out_off, NULL,
                             0u, summary_buf, summary_off, params);
}

bm_status bm_gpu_dss_ldlt_factor_f32_encode(
    bm_gpu_dss *ctx, void *cb, const bm_dss_symbolic *sym, const bm_dss_factor_desc *desc,
    void *values_buf, size_t values_off, void *factor_buf, size_t factor_off, void *piv_buf,
    size_t piv_off, void *det_out_buf, size_t det_out_off, void *inertia_out_buf,
    size_t inertia_out_off, void *summary_buf, size_t summary_off, const bm_dss_params *params)
{
    return encode_factor_api(ctx, cb, sym, BM_DSS_KIND_SYM, desc, values_buf, values_off,
                             factor_buf, factor_off, piv_buf, piv_off, det_out_buf, det_out_off,
                             inertia_out_buf, inertia_out_off, summary_buf, summary_off, params);
}

bm_status bm_gpu_dss_lu_factor_f32_encode(bm_gpu_dss *ctx, void *cb, const bm_dss_symbolic *sym,
                                          const bm_dss_factor_desc *desc, void *values_buf,
                                          size_t values_off, void *factor_buf, size_t factor_off,
                                          void *piv_buf, size_t piv_off, void *det_out_buf,
                                          size_t det_out_off, void *summary_buf,
                                          size_t summary_off, const bm_dss_params *params)
{
    return encode_factor_api(ctx, cb, sym, BM_DSS_KIND_UNSYM, desc, values_buf, values_off,
                             factor_buf, factor_off, piv_buf, piv_off, det_out_buf, det_out_off,
                             NULL, 0u, summary_buf, summary_off, params);
}

// ---------------------------------------------------------------------------
// Solves
// ---------------------------------------------------------------------------

typedef struct dss_scall {
    uint32_t kind;
    uint32_t op;       // DSS_OP_*
    uint32_t flags;
    uint32_t refine;
    uint32_t batch;
    uint32_t nrhs;
} dss_scall;

static bm_status check_solve_call(const bm_dss_symbolic *sym, const dss_scall *sc,
                                  uint64_t sz[12])
{
    bm_status st = check_solve_common(sym, sc->batch, sc->nrhs, sz);
    if (st != BM_OK) return st;
    if (sz[SZ_KIND] != sc->kind) return BM_ERR_ARG;
    return BM_OK;
}

static bm_status cpu_solve_call(const bm_dss_symbolic *sym, const dss_scall *s,
                                id<MTLBuffer> fac, id<MTLBuffer> piv, id<MTLBuffer> vals,
                                id<MTLBuffer> b, id<MTLBuffer> x, const bm_dss_params *params,
                                bm_dss_info *info)
{
    const float *f = (const float *)fac.contents;
    const int32_t *p = piv != nil ? (const int32_t *)piv.contents : NULL;
    const float *v = vals != nil ? (const float *)vals.contents : NULL;
    const float *bb = (const float *)b.contents;
    float *xx = (float *)x.contents;
    if (s->op != DSS_OP_SOLVE) {
        const bm_dss_trsv_desc d = {s->batch, s->nrhs,
                                    s->op == DSS_OP_L    ? BM_DSS_TRSV_L
                                    : s->op == DSS_OP_LT ? BM_DSS_TRSV_LT
                                                         : BM_DSS_TRSV_U,
                                    s->refine, s->flags};
        return bm_cpu_dss_trsv_f32(sym, &d, f, p, bb, xx, params, info);
    }
    const bm_dss_solve_desc d = {s->batch, s->nrhs, s->refine, 0u};
    if (s->kind == BM_DSS_KIND_SPD) return bm_cpu_dss_chol_solve_f32(sym, &d, f, v, bb, xx, params, info);
    if (s->kind == BM_DSS_KIND_SYM) {
        return bm_cpu_dss_ldlt_solve_f32(sym, &d, f, p, v, bb, xx, params, info);
    }
    return bm_cpu_dss_lu_solve_f32(sym, &d, f, p, v, bb, xx, params, info);
}

static bm_status finite_scan(const float *v, size_t count)
{
    uint32_t bad = 0u;
    for (size_t i = 0u; i < count; i++) bad |= !isfinite(v[i]);
    return bad != 0u ? BM_ERR_NONFINITE : BM_OK;
}

// Runs g items (matrices, or columns of one matrix) on the GPU and the rest
// on the CPU at the same time.
static bm_status hetero_solve_split(bm_gpu_dss *ctx, const bm_dss_symbolic *sym, BmDssPlan *pl,
                                    const dss_scall *s, const dss_sbufs *sb,
                                    const bm_dss_params *params, bm_dss_info *info,
                                    uint64_t key, double flops, uint32_t g)
{
    const uint32_t B = s->batch, K = s->nrhs;
    const size_t n = (size_t)pl->sz[SZ_N];
    const int by_batch = B >= 2u;
    const uint32_t gb = by_batch ? g : 1u, gk = by_batch ? K : g;
    const uint32_t cb_n = by_batch ? B - g : 1u, ck = by_batch ? K : K - g;
    const size_t gcols = (size_t)gb * gk;
    BmDssScratch *sc = ctx->sync_scratch;
    const int cal_wait = want_cal_wait(ctx, DSS_HOP_SOLVE, key);
    const int use_wait_ts = (info != NULL || cal_wait) ? 1 : 0;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) return BM_ERR_METAL;
    dss_sbufs gsb = *sb;
    gsb.sum = nil;
    bm_status st = encode_solve(ctx, cb, sc, pl, s->op, s->flags, s->refine, gb, gk, &gsb);
    if (st != BM_OK) return st;
    uint64_t sig = 0ull;
    if (!use_wait_ts) {
        sig = ++ctx->signal;
        [cb encodeSignalEvent:ctx->event value:sig];
    }
    [cb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    const size_t ff = (size_t)pl->sz[SZ_FF], pivs = (size_t)pl->sz[SZ_PIV];
    const size_t nnz = (size_t)pl->sz[SZ_NNZ];
    const size_t mo = by_batch ? g : 0u;        // first CPU matrix
    const size_t co = by_batch ? (size_t)g * K * n : (size_t)g * n;
    const float *bb = (const float *)sb->b.contents + co;
    float *xx = (float *)sb->x.contents + co;
    double stats[3] = {0.0, 0.0, 0.0};
    const size_t ccount = (size_t)cb_n * ck * n;
    bm_status cpu_err = finite_scan(bb, ccount);
    if (cpu_err == BM_OK) {
        cpu_err = bm_dss_cpu_solve_range(
            sym, s->kind, s->op, s->flags, s->refine, cb_n, ck,
            (const float *)sb->fac.contents + mo * ff,
            sb->piv != nil ? (const int32_t *)sb->piv.contents + mo * pivs : NULL,
            sb->vals != nil ? (const float *)sb->vals.contents + mo * nnz : NULL, bb, xx,
            req_threads(params), stats);
        if (cpu_err == BM_OK) cpu_err = finite_scan(xx, ccount);
    }
    const uint64_t t_cpu = bm_cpu_now_ns() - t0;
    uint64_t gns = 0ull;
    st = wait_hetero_gpu_locked(ctx, cb, sig, use_wait_ts, &gns);
    const uint64_t t_wall = bm_cpu_now_ns() - t0;
    if (st != BM_OK) return st;
    const float *sum = (const float *)sc->_b[SC_SUM].contents;
    const bm_status err = merge_err(summary_status(sum[3]), cpu_err);
    if (err == BM_OK) {
        const uint64_t lns = use_wait_ts ? measure_gpu_launch_ns(cb, t_wall, gns, t_cpu) : 0ull;
        hetero_record(ctx, DSS_HOP_SOLVE, key, flops * (double)gcols,
                      flops * (double)cb_n * ck, gns, t_cpu, lns, use_wait_ts);
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        const double all = (double)B * K * (double)n;
        const double gsq = (double)sum[0] * sum[0] * (double)gcols * (double)n;
        info->gpu_items = (uint32_t)gcols;
        info->cpu_items = cb_n * ck;
        info->output_rms = sqrt((gsq + stats[1]) / all);
        info->output_peak = fmax((double)sum[1], stats[2]);
        info->aux_value = fmax((double)sum[2], stats[0]);
        info->gpu_ns = (double)gns;
    }
    return err;
}

static bm_status gpu_only_solve(bm_gpu_dss *ctx, BmDssPlan *pl, const dss_scall *s,
                                const dss_sbufs *sb, bm_dss_info *info)
{
    BmDssScratch *sc = ctx->sync_scratch;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) return BM_ERR_METAL;
    dss_sbufs gsb = *sb;
    gsb.sum = nil;
    bm_status st = encode_solve(ctx, cb, sc, pl, s->op, s->flags, s->refine, s->batch, s->nrhs,
                                &gsb);
    if (st != BM_OK) return st;
    double gns = 0.0;
    st = commit_and_wait_locked(ctx, cb, info != NULL ? &gns : NULL);
    if (st != BM_OK) return st;
    const float *sum = (const float *)sc->_b[SC_SUM].contents;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = s->batch * s->nrhs;
        info->output_rms = sum[0];
        info->output_peak = sum[1];
        info->aux_value = sum[2];
        info->gpu_ns = gns;
    }
    return summary_status(sum[3]);
}

static bm_status hetero_solve_locked(bm_gpu_dss *ctx, const bm_dss_symbolic *sym, BmDssPlan *pl,
                                     const dss_scall *s, const dss_sbufs *sb,
                                     const bm_dss_params *params, bm_dss_info *info)
{
    const uint32_t B = s->batch, K = s->nrhs;
    const size_t n = (size_t)pl->sz[SZ_N];
    const double flops = sym_solve_flops(sym) * (s->op == DSS_OP_SOLVE ? 1.0 : 0.5);
    const double work = flops * B * K;
    const uint64_t key = mix_key(pl->uid, ((uint64_t)B << 32) | K, s->op | (s->refine << 4),
                                 s->flags);
    const double frac = hetero_choose_frac(ctx, DSS_HOP_SOLVE, key, work, 0.5);
    const int by_batch = B >= 2u;
    const uint32_t total = by_batch ? B : K;
    const uint64_t item_bytes = by_batch ? (uint64_t)K * n * 4u : (uint64_t)n * 4u;
    const uint64_t step = ((uintptr_t)sb->x.contents & 127u) == 0u ? cacheline_step_u64(item_bytes)
                                                                   : (uint64_t)total + 1u;
    if (!by_batch && ctx->user_split_frac <= 0.0f) {
        // The columns of one matrix share the GPU's level schedule, so its
        // time hardly follows its share: time the CPU alone, the split and
        // the GPU alone, and run the fastest.
        dss_hetero_state *tr = &ctx->hetero[DSS_HOP_SOLVE];
        const uint32_t cfg = tune_pick(tr);
        const uint64_t w0 = bm_cpu_now_ns();
        bm_status st;
        if (cfg == DSS_TUNE_CPU) {
            st = cpu_solve_call(sym, s, sb->fac, sb->piv, sb->vals, sb->b, sb->x, params, info);
        } else if (cfg == DSS_TUNE_GPU) {
            st = gpu_only_solve(ctx, pl, s, sb, info);
        } else {
            const uint32_t g =
                choose_gpu_items(total, frac > 0.0 ? frac : DSS_HETERO_MIN_FRAC, step, 1u);
            if (g == 0u) {
                st = cpu_solve_call(sym, s, sb->fac, sb->piv, sb->vals, sb->b, sb->x, params, info);
            } else {
                st = hetero_solve_split(ctx, sym, pl, s, sb, params, info, key, flops, g);
            }
        }
        if (st == BM_OK) tune_record(tr, cfg, bm_cpu_now_ns() - w0);
        return st;
    }
    uint32_t g = choose_gpu_items(total, frac, step, 1u);
    const int slower = g > 0u && hetero_gpu_slower(ctx, DSS_HOP_SOLVE, key,
                                                   work * (double)g / (double)total, work);
    if (slower) g = 0u;
    if (g == 0u) {
        if (frac <= 0.0 || slower) hetero_record_cpu_fallback(ctx, DSS_HOP_SOLVE, key);
        return cpu_solve_call(sym, s, sb->fac, sb->piv, sb->vals, sb->b, sb->x, params, info);
    }
    return hetero_solve_split(ctx, sym, pl, s, sb, params, info, key, flops, g);
}

static bm_status gpu_solve(bm_gpu_dss *ctx, const bm_dss_symbolic *sym, const dss_scall *s,
                           void *factor_buf, void *piv_buf, void *values_buf, void *b_buf,
                           void *x_buf, const bm_dss_params *params, bm_dss_info *info)
{
    @autoreleasepool {
        id<MTLBuffer> fac = (__bridge id<MTLBuffer>)factor_buf;
        id<MTLBuffer> piv = s->kind != BM_DSS_KIND_SPD ? (__bridge id<MTLBuffer>)piv_buf : nil;
        id<MTLBuffer> vals =
            s->op == DSS_OP_SOLVE && s->refine > 0u ? (__bridge id<MTLBuffer>)values_buf : nil;
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)b_buf;
        id<MTLBuffer> x = (__bridge id<MTLBuffer>)x_buf;
        if (fac == nil || b == nil || x == nil || (s->kind != BM_DSS_KIND_SPD && piv == nil) ||
            (s->op == DSS_OP_SOLVE && s->refine > 0u && vals == nil)) {
            return BM_ERR_ARG;
        }
        uint64_t sz[12];
        bm_status st = check_solve_call(sym, s, sz);
        if (st != BM_OK) return st;
        const size_t fac_b = (size_t)s->batch * (size_t)sz[SZ_FF] * 4u;
        const size_t piv_b = (size_t)s->batch * (size_t)sz[SZ_PIV] * 4u;
        const size_t val_b = (size_t)s->batch * (size_t)sz[SZ_NNZ] * 4u;
        const size_t col_b = (size_t)s->batch * s->nrhs * (size_t)sz[SZ_N] * 4u;
        if (!check_range4(fac, 0u, fac_b) || !check_range4(b, 0u, col_b) ||
            !check_range4(x, 0u, col_b)) {
            return BM_ERR_ARG;
        }
        if (piv != nil && !check_range4(piv, 0u, piv_b)) return BM_ERR_ARG;
        if (vals != nil && !check_range4(vals, 0u, val_b)) return BM_ERR_ARG;
        const dss_mtl_range outs[1] = {{x, 0u, col_b}};
        const dss_mtl_range ins[4] = {{fac, 0u, fac_b},
                                      {piv, 0u, piv != nil ? piv_b : 0u},
                                      {vals, 0u, vals != nil ? val_b : 0u},
                                      {b, 0u, col_b}};
        if (check_mtl_overlaps(outs, 1u, ins, 4u)) return BM_ERR_ARG;
        const int any_priv = is_private_buf(fac) || is_private_buf(piv) || is_private_buf(vals) ||
                             is_private_buf(b) || is_private_buf(x);
        if ((ctx->mode == BM_DSS_CPU || ctx->mode == BM_DSS_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const double work = sym_solve_flops(sym) * s->batch * s->nrhs;
        bm_dss_mode exec = resolve_sync_mode(ctx->mode, any_priv, s->batch * s->nrhs >= 4u ? 4u : 1u,
                                             work);
        BmDssPlan *pl = nil;
        if (exec != BM_DSS_CPU) {
            pl = get_plan(ctx, sym);
            if (pl == nil) return BM_ERR_MEMORY;
            st = check_solve_gpu(pl, s->batch, s->nrhs);
            if (st != BM_OK) {
                if (any_priv || exec == BM_DSS_GPU) return st;
                exec = BM_DSS_CPU;
            }
        }
        if (exec == BM_DSS_CPU) {
            return cpu_solve_call(sym, s, fac, piv, vals, b, x, params, info);
        }
        const dss_sbufs sb = {fac, 0u, piv, 0u, vals, 0u, b, 0u, x, 0u, nil, 0u};
        pthread_mutex_lock(&ctx->lock);
        if (exec == BM_DSS_HETERO) {
            st = hetero_solve_locked(ctx, sym, pl, s, &sb, params, info);
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        BmDssScratch *sc = ctx->sync_scratch;
        st = encode_solve(ctx, cb, sc, pl, s->op, s->flags, s->refine, s->batch, s->nrhs, &sb);
        double gns = 0.0;
        if (st == BM_OK) st = commit_and_wait_locked(ctx, cb, info != NULL ? &gns : NULL);
        if (st == BM_OK) {
            const float *sum = (const float *)sc->_b[SC_SUM].contents;
            if (info != NULL) {
                info->gpu_items = s->batch * s->nrhs;
                info->output_rms = sum[0];
                info->output_peak = sum[1];
                info->aux_value = sum[2];
                info->gpu_ns = gns;
            }
            st = summary_status(sum[3]);
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

static bm_status solve_entry(bm_gpu_dss *ctx, const bm_dss_symbolic *sym, uint32_t kind,
                             const bm_dss_solve_desc *desc, void *factor_buf, void *piv_buf,
                             void *values_buf, void *b_buf, void *x_buf,
                             const bm_dss_params *params, bm_dss_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL || sym == NULL) return BM_ERR_ARG;
    bm_status st = bm_dss_solve_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_dss_params_check(params);
    if (st != BM_OK) return st;
    const dss_scall s = {kind, DSS_OP_SOLVE, 0u, desc->refine, desc->batch, desc->nrhs};
    return gpu_solve(ctx, sym, &s, factor_buf, piv_buf, values_buf, b_buf, x_buf, params, info);
}

bm_status bm_gpu_dss_chol_solve_f32(bm_gpu_dss *ctx, const bm_dss_symbolic *sym,
                                    const bm_dss_solve_desc *desc, void *factor_buf,
                                    void *values_buf, void *b_buf, void *x_buf,
                                    const bm_dss_params *params, bm_dss_info *info)
{
    return solve_entry(ctx, sym, BM_DSS_KIND_SPD, desc, factor_buf, NULL, values_buf, b_buf,
                       x_buf, params, info);
}

bm_status bm_gpu_dss_ldlt_solve_f32(bm_gpu_dss *ctx, const bm_dss_symbolic *sym,
                                    const bm_dss_solve_desc *desc, void *factor_buf,
                                    void *piv_buf, void *values_buf, void *b_buf, void *x_buf,
                                    const bm_dss_params *params, bm_dss_info *info)
{
    return solve_entry(ctx, sym, BM_DSS_KIND_SYM, desc, factor_buf, piv_buf, values_buf, b_buf,
                       x_buf, params, info);
}

bm_status bm_gpu_dss_lu_solve_f32(bm_gpu_dss *ctx, const bm_dss_symbolic *sym,
                                  const bm_dss_solve_desc *desc, void *factor_buf, void *piv_buf,
                                  void *values_buf, void *b_buf, void *x_buf,
                                  const bm_dss_params *params, bm_dss_info *info)
{
    return solve_entry(ctx, sym, BM_DSS_KIND_UNSYM, desc, factor_buf, piv_buf, values_buf, b_buf,
                       x_buf, params, info);
}

bm_status bm_gpu_dss_trsv_f32(bm_gpu_dss *ctx, const bm_dss_symbolic *sym,
                              const bm_dss_trsv_desc *desc, void *factor_buf, void *piv_buf,
                              void *b_buf, void *x_buf, const bm_dss_params *params,
                              bm_dss_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL || sym == NULL) return BM_ERR_ARG;
    bm_status st = bm_dss_trsv_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_dss_params_check(params);
    if (st != BM_OK) return st;
    uint64_t sz[12];
    bm_dss_sym_sizes(sym, sz);
    const uint32_t kind = (uint32_t)sz[SZ_KIND];
    const uint32_t op = bm_dss_trsv_internal_op(kind, desc->op);
    if (op == DSS_NONE) return BM_ERR_ARG;
    const dss_scall s = {kind, op, desc->flags, desc->refine, desc->batch, desc->nrhs};
    return gpu_solve(ctx, sym, &s, factor_buf, piv_buf, NULL, b_buf, x_buf, params, info);
}

static bm_status encode_solve_api(bm_gpu_dss *ctx, void *cb_ptr, const bm_dss_symbolic *sym,
                                  const dss_scall *s, void *factor_buf, size_t factor_off,
                                  void *piv_buf, size_t piv_off, void *values_buf,
                                  size_t values_off, void *b_buf, size_t b_off, void *x_buf,
                                  size_t x_off, void *summary_buf, size_t summary_off)
{
    @autoreleasepool {
        id<MTLCommandBuffer> cb = nil;
        bm_status st = check_cb_ctx(ctx, cb_ptr, &cb);
        if (st != BM_OK) return st;
        id<MTLBuffer> fac = (__bridge id<MTLBuffer>)factor_buf;
        id<MTLBuffer> piv = s->kind != BM_DSS_KIND_SPD ? (__bridge id<MTLBuffer>)piv_buf : nil;
        id<MTLBuffer> vals =
            s->op == DSS_OP_SOLVE && s->refine > 0u ? (__bridge id<MTLBuffer>)values_buf : nil;
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)b_buf;
        id<MTLBuffer> x = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)summary_buf;
        if (fac == nil || b == nil || x == nil || (s->kind != BM_DSS_KIND_SPD && piv == nil) ||
            (s->op == DSS_OP_SOLVE && s->refine > 0u && vals == nil)) {
            return BM_ERR_ARG;
        }
        uint64_t sz[12];
        st = check_solve_call(sym, s, sz);
        if (st != BM_OK) return st;
        const size_t fac_b = (size_t)s->batch * (size_t)sz[SZ_FF] * 4u;
        const size_t piv_b = (size_t)s->batch * (size_t)sz[SZ_PIV] * 4u;
        const size_t val_b = (size_t)s->batch * (size_t)sz[SZ_NNZ] * 4u;
        const size_t col_b = (size_t)s->batch * s->nrhs * (size_t)sz[SZ_N] * 4u;
        if (!check_range4(fac, factor_off, fac_b) || !check_range4(b, b_off, col_b) ||
            !check_range4(x, x_off, col_b)) {
            return BM_ERR_ARG;
        }
        if (piv != nil && !check_range4(piv, piv_off, piv_b)) return BM_ERR_ARG;
        if (vals != nil && !check_range4(vals, values_off, val_b)) return BM_ERR_ARG;
        if (sm != nil && !check_range4(sm, summary_off, 16u)) return BM_ERR_ARG;
        const dss_mtl_range outs[2] = {{x, x_off, col_b}, {sm, summary_off, sm != nil ? 16u : 0u}};
        const dss_mtl_range ins[4] = {{fac, factor_off, fac_b},
                                      {piv, piv_off, piv != nil ? piv_b : 0u},
                                      {vals, values_off, vals != nil ? val_b : 0u},
                                      {b, b_off, col_b}};
        if (check_mtl_overlaps(outs, 2u, ins, 4u)) return BM_ERR_ARG;
        BmDssPlan *pl = get_plan(ctx, sym);
        if (pl == nil) return BM_ERR_MEMORY;
        st = check_solve_gpu(pl, s->batch, s->nrhs);
        if (st != BM_OK) return st;
        BmDssScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        const dss_sbufs sb = {fac, factor_off, piv, piv_off, vals, values_off,
                              b, b_off, x, x_off, sm, summary_off};
        st = encode_solve(ctx, cb, sc, pl, s->op, s->flags, s->refine, s->batch, s->nrhs, &sb);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

static bm_status solve_encode_entry(bm_gpu_dss *ctx, void *cb, const bm_dss_symbolic *sym,
                                    uint32_t kind, const bm_dss_solve_desc *desc,
                                    void *factor_buf, size_t factor_off, void *piv_buf,
                                    size_t piv_off, void *values_buf, size_t values_off,
                                    void *b_buf, size_t b_off, void *x_buf, size_t x_off,
                                    void *summary_buf, size_t summary_off,
                                    const bm_dss_params *params)
{
    if (ctx == NULL || sym == NULL) return BM_ERR_ARG;
    bm_status st = bm_dss_solve_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_dss_params_check(params);
    if (st != BM_OK) return st;
    const dss_scall s = {kind, DSS_OP_SOLVE, 0u, desc->refine, desc->batch, desc->nrhs};
    return encode_solve_api(ctx, cb, sym, &s, factor_buf, factor_off, piv_buf, piv_off,
                            values_buf, values_off, b_buf, b_off, x_buf, x_off, summary_buf,
                            summary_off);
}

bm_status bm_gpu_dss_chol_solve_f32_encode(bm_gpu_dss *ctx, void *cb, const bm_dss_symbolic *sym,
                                           const bm_dss_solve_desc *desc, void *factor_buf,
                                           size_t factor_off, void *values_buf,
                                           size_t values_off, void *b_buf, size_t b_off,
                                           void *x_buf, size_t x_off, void *summary_buf,
                                           size_t summary_off, const bm_dss_params *params)
{
    return solve_encode_entry(ctx, cb, sym, BM_DSS_KIND_SPD, desc, factor_buf, factor_off, NULL,
                              0u, values_buf, values_off, b_buf, b_off, x_buf, x_off, summary_buf,
                              summary_off, params);
}

bm_status bm_gpu_dss_ldlt_solve_f32_encode(bm_gpu_dss *ctx, void *cb, const bm_dss_symbolic *sym,
                                           const bm_dss_solve_desc *desc, void *factor_buf,
                                           size_t factor_off, void *piv_buf, size_t piv_off,
                                           void *values_buf, size_t values_off, void *b_buf,
                                           size_t b_off, void *x_buf, size_t x_off,
                                           void *summary_buf, size_t summary_off,
                                           const bm_dss_params *params)
{
    return solve_encode_entry(ctx, cb, sym, BM_DSS_KIND_SYM, desc, factor_buf, factor_off,
                              piv_buf, piv_off, values_buf, values_off, b_buf, b_off, x_buf,
                              x_off, summary_buf, summary_off, params);
}

bm_status bm_gpu_dss_lu_solve_f32_encode(bm_gpu_dss *ctx, void *cb, const bm_dss_symbolic *sym,
                                         const bm_dss_solve_desc *desc, void *factor_buf,
                                         size_t factor_off, void *piv_buf, size_t piv_off,
                                         void *values_buf, size_t values_off, void *b_buf,
                                         size_t b_off, void *x_buf, size_t x_off,
                                         void *summary_buf, size_t summary_off,
                                         const bm_dss_params *params)
{
    return solve_encode_entry(ctx, cb, sym, BM_DSS_KIND_UNSYM, desc, factor_buf, factor_off,
                              piv_buf, piv_off, values_buf, values_off, b_buf, b_off, x_buf,
                              x_off, summary_buf, summary_off, params);
}

bm_status bm_gpu_dss_trsv_f32_encode(bm_gpu_dss *ctx, void *cb, const bm_dss_symbolic *sym,
                                     const bm_dss_trsv_desc *desc, void *factor_buf,
                                     size_t factor_off, void *piv_buf, size_t piv_off,
                                     void *b_buf, size_t b_off, void *x_buf, size_t x_off,
                                     void *summary_buf, size_t summary_off,
                                     const bm_dss_params *params)
{
    if (ctx == NULL || sym == NULL) return BM_ERR_ARG;
    bm_status st = bm_dss_trsv_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_dss_params_check(params);
    if (st != BM_OK) return st;
    uint64_t sz[12];
    bm_dss_sym_sizes(sym, sz);
    const uint32_t kind = (uint32_t)sz[SZ_KIND];
    const uint32_t op = bm_dss_trsv_internal_op(kind, desc->op);
    if (op == DSS_NONE) return BM_ERR_ARG;
    const dss_scall s = {kind, op, desc->flags, desc->refine, desc->batch, desc->nrhs};
    return encode_solve_api(ctx, cb, sym, &s, factor_buf, factor_off, piv_buf, piv_off, NULL, 0u,
                            b_buf, b_off, x_buf, x_off, summary_buf, summary_off);
}
