// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "linalg_pool.h"
#include <baremetal/coding.h>

#define HIDDEN __attribute__((visibility("hidden")))
#define INLINE static inline __attribute__((always_inline))

#define G16_MOD 65535u
#define G16_TW_ENTRIES 32768u
#define G16_TAB_BYTES 128u
// Bytes of tile one thread keeps for the additive FFT (fits the L2 share of
// one core with room for the stripe rows streaming through).
#define FFT_TILE_BUDGET ((size_t)1u << 20)
#define MM_COL_ALIGN 64u
#define MM_MIN_PART ((uint64_t)16384u)

// ---------------------------------------------------------------------------
// Field tables
// ---------------------------------------------------------------------------

static uint8_t g8_exp[512];
static uint8_t g8_log[256];
static uint8_t g8_inv[256];
// g8_nib[c]: c * v for v = 0..15, then c * (v << 4).
static uint8_t g8_nib[256][32];
// g8_chien[c][p >> 4][p & 15] = alpha^(-c p).
static uint8_t g8_chien[255][16][16];

static uint16_t g16_pexp[65536];
static uint16_t g16_plog[65536];
static uint16_t g16_basis[16];
static uint16_t g16_c2p[65536];
static uint16_t g16_p2c[65536];
// Cantor-coordinate logarithms: g16_log[0] = 65535, g16_exp[65535] = 1.
static uint16_t g16_log[65536];
static uint16_t g16_exp[65536];

static pthread_once_t g_tables_once = PTHREAD_ONCE_INIT;

static inline uint8_t g8_mul(uint8_t a, uint8_t b)
{
    return (a != 0u && b != 0u) ? g8_exp[(uint32_t)g8_log[a] + g8_log[b]]
                                : (uint8_t)0u;
}

static inline uint16_t g16_pmul(uint16_t a, uint16_t b)
{
    if (a == 0u || b == 0u) return 0u;
    uint32_t s = (uint32_t)g16_plog[a] + g16_plog[b];
    if (s >= G16_MOD) s -= G16_MOD;
    return g16_pexp[s];
}

static inline uint32_t g16_fold(uint32_t s)
{
    return (s & 0xFFFFu) + (s >> 16);
}

static inline uint16_t g16_mul(uint16_t a, uint16_t b)
{
    if (a == 0u || b == 0u) return 0u;
    return g16_exp[g16_fold((uint32_t)g16_log[a] + g16_log[b])];
}

// One solution of x^2 + x = t (the one with Cantor bit 0 clear), or 0 when
// t has trace 1.
static uint16_t g16_half_trace_solve(uint16_t t)
{
    uint16_t vec[16] = {0};
    uint16_t combo[16] = {0};
    for (uint32_t b = 0u; b < 16u; b++) {
        const uint16_t x = (uint16_t)(1u << b);
        uint16_t v = (uint16_t)(g16_pmul(x, x) ^ x);
        uint16_t c = x;
        for (int bit = 15; bit >= 0 && v != 0u; bit--) {
            if (((v >> bit) & 1u) == 0u) continue;
            if (vec[bit] == 0u) {
                vec[bit] = v;
                combo[bit] = c;
                break;
            }
            v ^= vec[bit];
            c ^= combo[bit];
        }
    }
    uint16_t x = 0u;
    for (int bit = 15; bit >= 0; bit--) {
        if (((t >> bit) & 1u) == 0u) continue;
        if (vec[bit] == 0u) return 0u;
        t ^= vec[bit];
        x ^= combo[bit];
    }
    return (uint16_t)(x & ~1u);
}

static void tables_build(void)
{
    uint32_t x = 1u;
    for (uint32_t i = 0u; i < 255u; i++) {
        g8_exp[i] = (uint8_t)x;
        g8_log[x] = (uint8_t)i;
        x <<= 1;
        if ((x & 0x100u) != 0u) x ^= 0x11Du;
    }
    for (uint32_t i = 255u; i < 512u; i++) g8_exp[i] = g8_exp[i - 255u];
    g8_inv[0] = 0u;
    for (uint32_t a = 1u; a < 256u; a++) g8_inv[a] = g8_exp[255u - g8_log[a]];
    for (uint32_t c = 0u; c < 256u; c++) {
        for (uint32_t v = 0u; v < 16u; v++) {
            g8_nib[c][v] = g8_mul((uint8_t)c, (uint8_t)v);
            g8_nib[c][16u + v] = g8_mul((uint8_t)c, (uint8_t)(v << 4));
        }
    }
    for (uint32_t c = 0u; c < 255u; c++) {
        for (uint32_t p = 0u; p < 256u; p++) {
            const uint32_t e = (c * p) % 255u;
            g8_chien[c][p >> 4][p & 15u] = g8_exp[(255u - e) % 255u];
        }
    }

    x = 1u;
    for (uint32_t i = 0u; i < G16_MOD; i++) {
        g16_pexp[i] = (uint16_t)x;
        g16_plog[x] = (uint16_t)i;
        x <<= 1;
        if ((x & 0x10000u) != 0u) x ^= 0x1100Bu;
    }
    g16_pexp[G16_MOD] = g16_pexp[0];
    g16_plog[0] = (uint16_t)G16_MOD;
    g16_basis[0] = 1u;
    for (uint32_t i = 1u; i < 16u; i++) {
        g16_basis[i] = g16_half_trace_solve(g16_basis[i - 1u]);
    }
    g16_c2p[0] = 0u;
    for (uint32_t b = 0u; b < 16u; b++) {
        const uint32_t w = 1u << b;
        for (uint32_t j = 0u; j < w; j++) {
            g16_c2p[j | w] = (uint16_t)(g16_c2p[j] ^ g16_basis[b]);
        }
    }
    for (uint32_t c = 0u; c < 65536u; c++) g16_p2c[g16_c2p[c]] = (uint16_t)c;
    g16_log[0] = (uint16_t)G16_MOD;
    for (uint32_t c = 1u; c < 65536u; c++) g16_log[c] = g16_plog[g16_c2p[c]];
    for (uint32_t l = 0u; l < G16_MOD; l++) g16_exp[l] = g16_p2c[g16_pexp[l]];
    g16_exp[G16_MOD] = g16_exp[0];
}

static void tables_init(void)
{
    pthread_once(&g_tables_once, tables_build);
}

HIDDEN const uint8_t *bm_coding_gf8_exp_table(void)
{
    tables_init();
    return g8_exp;
}

HIDDEN const uint8_t *bm_coding_gf8_log_table(void)
{
    tables_init();
    return g8_log;
}

HIDDEN const uint16_t *bm_coding_gf16_log_table(void)
{
    tables_init();
    return g16_log;
}

HIDDEN const uint16_t *bm_coding_gf16_exp_table(void)
{
    tables_init();
    return g16_exp;
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

static inline int mul_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0u && b > UINT64_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int ptr_overlap(const void *a, uint64_t alen, const void *b,
                              uint64_t blen)
{
    if (a == NULL || b == NULL || alen == 0u || blen == 0u) return 0;
    const uintptr_t ua = (uintptr_t)a;
    const uintptr_t ub = (uintptr_t)b;
    if (ua < ub) return (uint64_t)(ub - ua) < alen;
    return (uint64_t)(ua - ub) < blen;
}

static inline uint32_t next_pow2(uint32_t v)
{
    uint32_t p = 1u;
    while (p < v) p <<= 1;
    return p;
}

static inline uint32_t log2_u32(uint32_t v)
{
    uint32_t l = 0u;
    while ((1u << l) < v) l++;
    return l;
}

static uint32_t resolve_threads(const bm_coding_params *params,
                                uint64_t work_bytes)
{
    if (params != NULL && params->threads > 0u) return params->threads;
    uint32_t nt = bm_linalg_parts_for((size_t)work_bytes);
    if (nt == 0u) nt = 1u;
    if (nt > BM_CODING_MAX_THREADS) nt = BM_CODING_MAX_THREADS;
    return nt;
}

typedef struct cod_tls {
    uint8_t *buf;
    size_t cap;
} cod_tls;

static pthread_key_t g_tls_key;
static pthread_once_t g_tls_once = PTHREAD_ONCE_INIT;
static int g_tls_ready;

static void cod_tls_free(void *ptr)
{
    cod_tls *t = (cod_tls *)ptr;
    if (t == NULL) return;
    free(t->buf);
    free(t);
}

static void cod_tls_init(void)
{
    if (pthread_key_create(&g_tls_key, cod_tls_free) == 0) g_tls_ready = 1;
}

static uint8_t *scratch_get(size_t bytes)
{
    pthread_once(&g_tls_once, cod_tls_init);
    if (!g_tls_ready) return NULL;
    cod_tls *t = (cod_tls *)pthread_getspecific(g_tls_key);
    if (t == NULL) {
        t = (cod_tls *)calloc(1u, sizeof *t);
        if (t == NULL) return NULL;
        if (pthread_setspecific(g_tls_key, t) != 0) {
            free(t);
            return NULL;
        }
    }
    if (t->cap < bytes) {
        uint8_t *nb = (uint8_t *)malloc(bytes);
        if (nb == NULL) return NULL;
        free(t->buf);
        t->buf = nb;
        t->cap = bytes;
    }
    return t->buf;
}

// ---------------------------------------------------------------------------
// GF(2^8) rows: dst ^= f * src, row *= f (NEON split-nibble tables)
// ---------------------------------------------------------------------------

static void g8_row_axpy(uint8_t *dst, const uint8_t *src, uint8_t f, size_t n)
{
    const uint8x16_t m4 = vdupq_n_u8(15u);
    const uint8x16_t tl = vld1q_u8(g8_nib[f]);
    const uint8x16_t th = vld1q_u8(g8_nib[f] + 16);
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        const uint8x16_t x = vld1q_u8(src + i);
        const uint8x16_t p = veorq_u8(vqtbl1q_u8(tl, vandq_u8(x, m4)),
                                      vqtbl1q_u8(th, vshrq_n_u8(x, 4)));
        vst1q_u8(dst + i, veorq_u8(vld1q_u8(dst + i), p));
    }
    for (; i < n; i++) dst[i] ^= g8_mul(f, src[i]);
}

static void g8_row_scale(uint8_t *row, uint8_t f, size_t n)
{
    const uint8x16_t m4 = vdupq_n_u8(15u);
    const uint8x16_t tl = vld1q_u8(g8_nib[f]);
    const uint8x16_t th = vld1q_u8(g8_nib[f] + 16);
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        const uint8x16_t x = vld1q_u8(row + i);
        vst1q_u8(row + i, veorq_u8(vqtbl1q_u8(tl, vandq_u8(x, m4)),
                                   vqtbl1q_u8(th, vshrq_n_u8(x, 4))));
    }
    for (; i < n; i++) row[i] = g8_mul(f, row[i]);
}

// Gauss-Jordan on an n x 2n augmented matrix with the first nonzero entry at
// or below the current rank as pivot. Returns the rank of the left half.
static uint32_t g8_gauss_jordan(uint32_t n, uint8_t *aug)
{
    const size_t w = 2u * (size_t)n;
    uint32_t rank = 0u;
    for (uint32_t c = 0u; c < n && rank < n; c++) {
        uint32_t p = rank;
        while (p < n && aug[(size_t)p * w + c] == 0u) p++;
        if (p == n) continue;
        uint8_t *pr = aug + (size_t)rank * w;
        if (p != rank) {
            uint8_t *qr = aug + (size_t)p * w;
            for (size_t i = 0u; i < w; i++) {
                const uint8_t t = pr[i];
                pr[i] = qr[i];
                qr[i] = t;
            }
        }
        g8_row_scale(pr + c, g8_inv[pr[c]], w - c);
        for (uint32_t r = 0u; r < n; r++) {
            if (r == rank) continue;
            uint8_t *rr = aug + (size_t)r * w;
            const uint8_t f = rr[c];
            if (f != 0u) g8_row_axpy(rr + c, pr + c, f, w - c);
        }
        rank++;
    }
    return rank;
}

static uint32_t g8_invert_into(uint32_t n, const uint8_t *a, uint8_t *inv,
                               uint8_t *aug)
{
    const size_t w = 2u * (size_t)n;
    for (uint32_t r = 0u; r < n; r++) {
        memcpy(aug + (size_t)r * w, a + (size_t)r * n, n);
        memset(aug + (size_t)r * w + n, 0, n);
        aug[(size_t)r * w + n + r] = 1u;
    }
    const uint32_t rank = g8_gauss_jordan(n, aug);
    if (rank == n) {
        for (uint32_t r = 0u; r < n; r++) {
            memcpy(inv + (size_t)r * n, aug + (size_t)r * w + n, n);
        }
    }
    return rank;
}

// ---------------------------------------------------------------------------
// GF(2^8) matrix times rows: out_r[c] = sum_j mat[r][j] * in_j[c]
// ---------------------------------------------------------------------------

INLINE void g8_mm_rows(int R, uint32_t rows_in, const uint8_t *mat,
                       size_t mstride, const uint8_t *const *in,
                       uint8_t *const *out, size_t c0, size_t c1)
{
    const uint8x16_t m4 = vdupq_n_u8(15u);
    size_t c = c0;
    for (; c + 64u <= c1; c += 64u) {
        uint8x16_t a[4][4];
        for (int r = 0; r < 4; r++) {
            for (int v = 0; v < 4; v++) a[r][v] = vdupq_n_u8(0u);
        }
        for (uint32_t j = 0u; j < rows_in; j++) {
            const uint8_t *src = in[j] + c;
            uint8x16_t l[4], h[4];
            for (int v = 0; v < 4; v++) {
                const uint8x16_t x = vld1q_u8(src + 16 * v);
                l[v] = vandq_u8(x, m4);
                h[v] = vshrq_n_u8(x, 4);
            }
            for (int r = 0; r < R; r++) {
                const uint8_t *t = g8_nib[mat[(size_t)r * mstride + j]];
                const uint8x16_t tl = vld1q_u8(t);
                const uint8x16_t th = vld1q_u8(t + 16);
                for (int v = 0; v < 4; v++) {
                    a[r][v] = veor3q_u8(a[r][v], vqtbl1q_u8(tl, l[v]),
                                        vqtbl1q_u8(th, h[v]));
                }
            }
        }
        for (int r = 0; r < R; r++) {
            for (int v = 0; v < 4; v++) vst1q_u8(out[r] + c + 16 * v, a[r][v]);
        }
    }
    for (; c + 16u <= c1; c += 16u) {
        uint8x16_t a[4];
        for (int r = 0; r < 4; r++) a[r] = vdupq_n_u8(0u);
        for (uint32_t j = 0u; j < rows_in; j++) {
            const uint8x16_t x = vld1q_u8(in[j] + c);
            const uint8x16_t l = vandq_u8(x, m4);
            const uint8x16_t h = vshrq_n_u8(x, 4);
            for (int r = 0; r < R; r++) {
                const uint8_t *t = g8_nib[mat[(size_t)r * mstride + j]];
                a[r] = veor3q_u8(a[r], vqtbl1q_u8(vld1q_u8(t), l),
                                 vqtbl1q_u8(vld1q_u8(t + 16), h));
            }
        }
        for (int r = 0; r < R; r++) vst1q_u8(out[r] + c, a[r]);
    }
    for (; c < c1; c++) {
        for (int r = 0; r < R; r++) {
            uint8_t acc = 0u;
            for (uint32_t j = 0u; j < rows_in; j++) {
                acc ^= g8_mul(mat[(size_t)r * mstride + j], in[j][c]);
            }
            out[r][c] = acc;
        }
    }
}

static void g8_mm_block(uint32_t rows_out, uint32_t rows_in,
                        const uint8_t *mat, const uint8_t *const *in,
                        uint8_t *const *out, size_t c0, size_t c1)
{
    size_t blk = ((size_t)131072u / (rows_in > 0u ? rows_in : 1u)) & ~(size_t)63u;
    if (blk < 256u) blk = 256u;
    if (rows_out <= 4u) blk = c1 - c0;
    for (size_t b0 = c0; b0 < c1; b0 += blk) {
        const size_t b1 = (c1 - b0 > blk) ? b0 + blk : c1;
        uint32_t r = 0u;
        for (; r + 4u <= rows_out; r += 4u) {
            g8_mm_rows(4, rows_in, mat + (size_t)r * rows_in, rows_in, in,
                       out + r, b0, b1);
        }
        const uint8_t *mr = mat + (size_t)r * rows_in;
        switch (rows_out - r) {
        case 3u: g8_mm_rows(3, rows_in, mr, rows_in, in, out + r, b0, b1); break;
        case 2u: g8_mm_rows(2, rows_in, mr, rows_in, in, out + r, b0, b1); break;
        case 1u: g8_mm_rows(1, rows_in, mr, rows_in, in, out + r, b0, b1); break;
        default: break;
        }
    }
}

typedef struct mm_job {
    uint32_t rows_out;
    uint32_t rows_in;
    const uint8_t *mat;
    const uint8_t *const *in;
    uint8_t *const *out;
    uint64_t c0;
    uint64_t c1;
} mm_job;

static void mm_part(void *ctx, uint32_t idx, uint32_t chunks)
{
    const mm_job *jb = (const mm_job *)ctx;
    const uint64_t span = jb->c1 - jb->c0;
    uint64_t lo = jb->c0 + ((span * idx / chunks) & ~(uint64_t)(MM_COL_ALIGN - 1u));
    uint64_t hi = idx + 1u == chunks
                      ? jb->c1
                      : jb->c0 + ((span * (idx + 1u) / chunks) &
                                  ~(uint64_t)(MM_COL_ALIGN - 1u));
    if (hi > lo) {
        g8_mm_block(jb->rows_out, jb->rows_in, jb->mat, jb->in, jb->out,
                    (size_t)lo, (size_t)hi);
    }
}

HIDDEN void bm_coding_cpu_gf8_mm(uint32_t rows_out, uint32_t rows_in,
                                 const uint8_t *mat, const uint8_t *const *in,
                                 uint8_t *const *out, uint64_t c0, uint64_t c1,
                                 uint32_t threads)
{
    tables_init();
    if (c1 <= c0 || rows_out == 0u) return;
    mm_job jb = {rows_out, rows_in, mat, in, out, c0, c1};
    const uint64_t span = c1 - c0;
    uint64_t chunks = (uint64_t)threads * 4u;
    const uint64_t by_size = span / MM_MIN_PART + 1u;
    if (chunks > by_size) chunks = by_size;
    if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
    if (chunks == 0u) chunks = 1u;
    if (threads <= 1u || chunks == 1u) {
        mm_part(&jb, 0u, 1u);
        return;
    }
    bm_pool_run(mm_part, &jb, threads, (uint32_t)chunks);
}

static void rs_cauchy(uint32_t k, uint32_t m, uint8_t *c)
{
    for (uint32_t i = 0u; i < m; i++) {
        for (uint32_t j = 0u; j < k; j++) {
            c[(size_t)i * k + j] = g8_inv[(k + i) ^ j];
        }
    }
}

// Rows of the reconstruction: src receives the k surviving shard indices
// (ascending, the first k not erased) and mat the n_erased x k matrix that
// maps them to the erased shards. Inputs are already validated.
HIDDEN bm_status bm_coding_rs_recon_plan(uint32_t k, uint32_t m,
                                         const uint32_t *erased,
                                         uint32_t n_erased, uint32_t *src,
                                         uint8_t *mat)
{
    tables_init();
    uint8_t gone[256];
    memset(gone, 0, sizeof gone);
    for (uint32_t q = 0u; q < n_erased; q++) gone[erased[q]] = 1u;
    uint32_t ns = 0u;
    int identity = 1;
    for (uint32_t i = 0u; i < k + m && ns < k; i++) {
        if (gone[i] != 0u) continue;
        if (i != ns) identity = 0;
        src[ns++] = i;
    }
    uint8_t *cm = (uint8_t *)malloc((size_t)m * k);
    if (cm == NULL) return BM_ERR_MEMORY;
    rs_cauchy(k, m, cm);
    if (identity) {
        for (uint32_t q = 0u; q < n_erased; q++) {
            memcpy(mat + (size_t)q * k, cm + (size_t)(erased[q] - k) * k, k);
        }
        free(cm);
        return BM_OK;
    }
    uint8_t *a = (uint8_t *)malloc((size_t)k * k);
    uint8_t *inv = (uint8_t *)malloc((size_t)k * k);
    uint8_t *aug = (uint8_t *)malloc((size_t)k * k * 2u);
    if (a == NULL || inv == NULL || aug == NULL) {
        free(cm);
        free(a);
        free(inv);
        free(aug);
        return BM_ERR_MEMORY;
    }
    for (uint32_t q = 0u; q < k; q++) {
        uint8_t *row = a + (size_t)q * k;
        if (src[q] < k) {
            memset(row, 0, k);
            row[src[q]] = 1u;
        } else {
            memcpy(row, cm + (size_t)(src[q] - k) * k, k);
        }
    }
    const uint32_t rank = g8_invert_into(k, a, inv, aug);
    bm_status st = rank == k ? BM_OK : BM_ERR_RANGE;
    for (uint32_t q = 0u; st == BM_OK && q < n_erased; q++) {
        uint8_t *row = mat + (size_t)q * k;
        const uint32_t e = erased[q];
        if (e < k) {
            memcpy(row, inv + (size_t)e * k, k);
            continue;
        }
        const uint8_t *cr = cm + (size_t)(e - k) * k;
        memset(row, 0, k);
        for (uint32_t t = 0u; t < k; t++) {
            if (cr[t] != 0u) g8_row_axpy(row, inv + (size_t)t * k, cr[t], k);
        }
    }
    free(cm);
    free(a);
    free(inv);
    free(aug);
    return st;
}

// ---------------------------------------------------------------------------
// GF(2^16) additive FFT on column tiles. A tile row holds W bytes as
// 32-byte groups of 16 low bytes then 16 high bytes of 16 symbols.
// ---------------------------------------------------------------------------

static uint8_t *g16_tw;
static atomic_uint g16_tw_built;
static pthread_mutex_t g16_tw_lock = PTHREAD_MUTEX_INITIALIZER;
static uint32_t *g16_lw[17];
static pthread_mutex_t g16_lw_lock = PTHREAD_MUTEX_INITIALIZER;

__attribute__((destructor)) static void coding_cpu_cleanup(void)
{
    pthread_mutex_lock(&g16_tw_lock);
    free(g16_tw);
    g16_tw = NULL;
    atomic_store_explicit(&g16_tw_built, 0u, memory_order_relaxed);
    pthread_mutex_unlock(&g16_tw_lock);

    pthread_mutex_lock(&g16_lw_lock);
    for (int i = 0; i < 17; i++) {
        free(g16_lw[i]);
        g16_lw[i] = NULL;
    }
    pthread_mutex_unlock(&g16_lw_lock);
}

// Split tables of y -> c * y: low bytes of the four nibble tables, then the
// high bytes.
static void g16_build_tab(uint16_t c, uint8_t *out)
{
    uint16_t pb[16];
    for (uint32_t b = 0u; b < 16u; b++) pb[b] = g16_mul(c, (uint16_t)(1u << b));
    for (uint32_t q = 0u; q < 4u; q++) {
        uint16_t t[16];
        t[0] = 0u;
        for (uint32_t v = 1u; v < 16u; v++) {
            t[v] = (uint16_t)(t[v & (v - 1u)] ^ pb[4u * q + (uint32_t)__builtin_ctz(v)]);
        }
        for (uint32_t v = 0u; v < 16u; v++) {
            out[16u * q + v] = (uint8_t)t[v];
            out[64u + 16u * q + v] = (uint8_t)(t[v] >> 8);
        }
    }
}

// Tables for every even multiplier below c_end, built once and kept.
static const uint8_t *g16_twiddles(uint32_t c_end)
{
    uint32_t need = (c_end + 1u) >> 1;
    if (need > G16_TW_ENTRIES) need = G16_TW_ENTRIES;
    if (atomic_load_explicit(&g16_tw_built, memory_order_acquire) >= need) {
        return g16_tw;
    }
    pthread_mutex_lock(&g16_tw_lock);
    if (g16_tw == NULL) {
        g16_tw = (uint8_t *)malloc((size_t)G16_TW_ENTRIES * G16_TAB_BYTES);
        if (g16_tw == NULL) {
            pthread_mutex_unlock(&g16_tw_lock);
            return NULL;
        }
    }
    const uint32_t have = atomic_load_explicit(&g16_tw_built, memory_order_relaxed);
    for (uint32_t e = have; e < need; e++) {
        g16_build_tab((uint16_t)(2u * e), g16_tw + (size_t)e * G16_TAB_BYTES);
    }
    if (need > have) {
        atomic_store_explicit(&g16_tw_built, need, memory_order_release);
    }
    const uint8_t *tw = g16_tw;
    pthread_mutex_unlock(&g16_tw_lock);
    return tw;
}

typedef struct g16t {
    uint8x16_t t[8];
} g16t;

INLINE g16t g16t_load(const uint8_t *p)
{
    g16t r;
    for (int i = 0; i < 8; i++) r.t[i] = vld1q_u8(p + 16 * i);
    return r;
}

INLINE void g16v_mul(const g16t *T, uint8x16_t lo, uint8x16_t hi,
                     uint8x16_t *pl, uint8x16_t *ph)
{
    const uint8x16_t m4 = vdupq_n_u8(15u);
    const uint8x16_t n0 = vandq_u8(lo, m4);
    const uint8x16_t n1 = vshrq_n_u8(lo, 4);
    const uint8x16_t n2 = vandq_u8(hi, m4);
    const uint8x16_t n3 = vshrq_n_u8(hi, 4);
    *pl = veor3q_u8(veorq_u8(vqtbl1q_u8(T->t[0], n0), vqtbl1q_u8(T->t[1], n1)),
                    vqtbl1q_u8(T->t[2], n2), vqtbl1q_u8(T->t[3], n3));
    *ph = veor3q_u8(veorq_u8(vqtbl1q_u8(T->t[4], n0), vqtbl1q_u8(T->t[5], n1)),
                    vqtbl1q_u8(T->t[6], n2), vqtbl1q_u8(T->t[7], n3));
}

static void g16_xor_rows(uint8_t *dst, const uint8_t *src, size_t bytes)
{
    size_t o = 0u;
    for (; o + 64u <= bytes; o += 64u) {
        for (int v = 0; v < 4; v++) {
            vst1q_u8(dst + o + 16 * v, veorq_u8(vld1q_u8(dst + o + 16 * v),
                                                vld1q_u8(src + o + 16 * v)));
        }
    }
    for (; o + 16u <= bytes; o += 16u) {
        vst1q_u8(dst + o, veorq_u8(vld1q_u8(dst + o), vld1q_u8(src + o)));
    }
    for (; o < bytes; o++) dst[o] ^= src[o];
}

// x ^= c y; y ^= x.
static void g16_fft_bfly(uint8_t *x, uint8_t *y, size_t W, const uint8_t *tab)
{
    if (tab == NULL) {
        g16_xor_rows(y, x, W);
        return;
    }
    const g16t T = g16t_load(tab);
    for (size_t o = 0u; o < W; o += 32u) {
        uint8x16_t xl = vld1q_u8(x + o), xh = vld1q_u8(x + o + 16u);
        uint8x16_t yl = vld1q_u8(y + o), yh = vld1q_u8(y + o + 16u);
        uint8x16_t pl, ph;
        g16v_mul(&T, yl, yh, &pl, &ph);
        xl = veorq_u8(xl, pl);
        xh = veorq_u8(xh, ph);
        vst1q_u8(x + o, xl);
        vst1q_u8(x + o + 16u, xh);
        vst1q_u8(y + o, veorq_u8(yl, xl));
        vst1q_u8(y + o + 16u, veorq_u8(yh, xh));
    }
}

// y ^= x; x ^= c y.
static void g16_ifft_bfly(uint8_t *x, uint8_t *y, size_t W, const uint8_t *tab)
{
    if (tab == NULL) {
        g16_xor_rows(y, x, W);
        return;
    }
    const g16t T = g16t_load(tab);
    for (size_t o = 0u; o < W; o += 32u) {
        uint8x16_t xl = vld1q_u8(x + o), xh = vld1q_u8(x + o + 16u);
        const uint8x16_t yl = veorq_u8(vld1q_u8(y + o), xl);
        const uint8x16_t yh = veorq_u8(vld1q_u8(y + o + 16u), xh);
        uint8x16_t pl, ph;
        g16v_mul(&T, yl, yh, &pl, &ph);
        vst1q_u8(y + o, yl);
        vst1q_u8(y + o + 16u, yh);
        vst1q_u8(x + o, veorq_u8(xl, pl));
        vst1q_u8(x + o + 16u, veorq_u8(xh, ph));
    }
}

static void g16_row_mul(uint8_t *row, size_t W, const uint8_t *tab)
{
    const g16t T = g16t_load(tab);
    for (size_t o = 0u; o < W; o += 32u) {
        uint8x16_t pl, ph;
        g16v_mul(&T, vld1q_u8(row + o), vld1q_u8(row + o + 16u), &pl, &ph);
        vst1q_u8(row + o, pl);
        vst1q_u8(row + o + 16u, ph);
    }
}

// Interleaved symbols [src, src + w) to tile layout, zero-padded to W.
static void g16_row_in(uint8_t *dst, const uint8_t *src, size_t w, size_t W)
{
    size_t o = 0u;
    for (; o + 32u <= w; o += 32u) {
        const uint8x16x2_t v = vld2q_u8(src + o);
        vst1q_u8(dst + o, v.val[0]);
        vst1q_u8(dst + o + 16u, v.val[1]);
    }
    if (o < w) {
        uint8_t tmp[32];
        memset(tmp, 0, sizeof tmp);
        memcpy(tmp, src + o, w - o);
        const uint8x16x2_t v = vld2q_u8(tmp);
        vst1q_u8(dst + o, v.val[0]);
        vst1q_u8(dst + o + 16u, v.val[1]);
        o += 32u;
    }
    if (o < W) memset(dst + o, 0, W - o);
}

static void g16_row_out(uint8_t *dst, const uint8_t *src, size_t w)
{
    size_t o = 0u;
    for (; o + 32u <= w; o += 32u) {
        uint8x16x2_t v;
        v.val[0] = vld1q_u8(src + o);
        v.val[1] = vld1q_u8(src + o + 16u);
        vst2q_u8(dst + o, v);
    }
    if (o < w) {
        uint8_t tmp[32];
        uint8x16x2_t v;
        v.val[0] = vld1q_u8(src + o);
        v.val[1] = vld1q_u8(src + o + 16u);
        vst2q_u8(tmp, v);
        memcpy(dst + o, tmp, w - o);
    }
}

static void tile_ifft(uint8_t *t, size_t W, uint32_t N, uint32_t pos,
                      uint32_t trunc, const uint8_t *tw)
{
    uint32_t i = 0u;
    for (uint32_t d = 1u; d < N; d <<= 1, i++) {
        for (uint32_t r = 0u; r < trunc; r += 2u * d) {
            const uint32_t c = (pos + r) >> i;
            const uint8_t *tab =
                c != 0u ? tw + (size_t)(c >> 1) * G16_TAB_BYTES : NULL;
            for (uint32_t q = 0u; q < d; q++) {
                g16_ifft_bfly(t + (size_t)(r + q) * W, t + (size_t)(r + q + d) * W,
                              W, tab);
            }
        }
    }
}

// need, when given, counts wanted output rows below each index (N + 1
// entries); blocks holding none are skipped at every layer.
static void tile_fft(uint8_t *t, size_t W, uint32_t N, uint32_t pos,
                     uint32_t trunc, const uint32_t *need, const uint8_t *tw)
{
    if (N < 2u) return;
    int i = (int)log2_u32(N) - 1;
    for (uint32_t d = N >> 1; d >= 1u; d >>= 1, i--) {
        for (uint32_t r = 0u; r < trunc; r += 2u * d) {
            if (need != NULL && need[r + 2u * d] == need[r]) continue;
            const uint32_t c = (pos + r) >> i;
            const uint8_t *tab =
                c != 0u ? tw + (size_t)(c >> 1) * G16_TAB_BYTES : NULL;
            for (uint32_t q = 0u; q < d; q++) {
                g16_fft_bfly(t + (size_t)(r + q) * W, t + (size_t)(r + q + d) * W,
                             W, tab);
            }
        }
    }
}

// Formal derivative in the novel polynomial basis: row j gains row j | 2^b
// for every bit b clear in j.
static void tile_deriv(uint8_t *t, size_t W, uint32_t N)
{
    for (uint32_t i = 1u; i < N; i++) {
        const uint32_t w = i & (0u - i);
        g16_xor_rows(t + (size_t)(i - w) * W, t + (size_t)i * W, (size_t)w * W);
    }
}

static size_t fft_tile_width(uint32_t rows, uint64_t span)
{
    size_t w = FFT_TILE_BUDGET / rows;
    w &= ~(size_t)63u;
    if (w < 64u) w = 64u;
    if (w > 8192u) w = 8192u;
    const uint64_t span_up = (span + 63u) & ~(uint64_t)63u;
    if ((uint64_t)w > span_up) w = (size_t)span_up;
    return w;
}

typedef struct fenc_job {
    uint32_t k, m, mp, nch;
    uint64_t len;
    const uint8_t *data;
    uint8_t *parity;
    uint64_t c0, c1;
    size_t W;
    uint64_t ntiles;
    const uint8_t *tw;
    atomic_int oom;
} fenc_job;

static void fenc_tile(fenc_job *jb, uint64_t col, size_t w, uint8_t *acc,
                      uint8_t *tmp)
{
    const size_t W = jb->W;
    const uint32_t mp = jb->mp;
    for (uint32_t ch = 0u; ch < jb->nch; ch++) {
        const uint32_t base = ch * mp;
        const uint32_t rows = jb->k - base < mp ? jb->k - base : mp;
        uint8_t *dst = ch != 0u ? tmp : acc;
        for (uint32_t q = 0u; q < rows; q++) {
            g16_row_in(dst + (size_t)q * W,
                       jb->data + (uint64_t)(base + q) * jb->len + col, w, W);
        }
        if (rows < mp) memset(dst + (size_t)rows * W, 0, (size_t)(mp - rows) * W);
        tile_ifft(dst, W, mp, mp * (ch + 1u), rows, jb->tw);
        if (ch != 0u) g16_xor_rows(acc, tmp, (size_t)mp * W);
    }
    tile_fft(acc, W, mp, 0u, jb->m, NULL, jb->tw);
    for (uint32_t q = 0u; q < jb->m; q++) {
        g16_row_out(jb->parity + (uint64_t)q * jb->len + col, acc + (size_t)q * W, w);
    }
}

static void fenc_part(void *ctx, uint32_t idx, uint32_t chunks)
{
    fenc_job *jb = (fenc_job *)ctx;
    const uint64_t t0 = jb->ntiles * idx / chunks;
    const uint64_t t1 = jb->ntiles * (idx + 1u) / chunks;
    if (t1 <= t0) return;
    uint8_t *s = scratch_get(2u * (size_t)jb->mp * jb->W);
    if (s == NULL) {
        atomic_store(&jb->oom, 1);
        return;
    }
    for (uint64_t t = t0; t < t1; t++) {
        const uint64_t col = jb->c0 + t * jb->W;
        const uint64_t rem = jb->c1 - col;
        const size_t w = rem < jb->W ? (size_t)rem : jb->W;
        fenc_tile(jb, col, w, s, s + (size_t)jb->mp * jb->W);
    }
}

static uint32_t pool_chunks(uint64_t items, uint32_t threads)
{
    uint64_t c = items;
    if (c > (uint64_t)threads * 4u) c = (uint64_t)threads * 4u;
    if (c > BM_POOL_MAX_CHUNKS) c = BM_POOL_MAX_CHUNKS;
    if (c == 0u) c = 1u;
    return (uint32_t)c;
}

static void run_parts(bm_pool_part part, void *ctx, uint32_t threads,
                      uint32_t chunks)
{
    if (threads <= 1u || chunks <= 1u) {
        for (uint32_t i = 0u; i < chunks; i++) part(ctx, i, chunks);
        return;
    }
    bm_pool_run(part, ctx, threads, chunks);
}

HIDDEN bm_status bm_coding_cpu_fft_encode_cols(uint32_t k, uint32_t m,
                                               uint64_t len,
                                               const uint8_t *data,
                                               uint8_t *parity, uint64_t c0,
                                               uint64_t c1, uint32_t threads)
{
    tables_init();
    if (c1 <= c0) return BM_OK;
    const uint32_t mp = next_pow2(m);
    const uint32_t nch = (k + mp - 1u) / mp;
    const uint8_t *tw = g16_twiddles(mp * (nch + 1u));
    if (tw == NULL) return BM_ERR_MEMORY;
    fenc_job jb;
    jb.k = k;
    jb.m = m;
    jb.mp = mp;
    jb.nch = nch;
    jb.len = len;
    jb.data = data;
    jb.parity = parity;
    jb.c0 = c0;
    jb.c1 = c1;
    jb.W = fft_tile_width(2u * mp, c1 - c0);
    jb.ntiles = (c1 - c0 + jb.W - 1u) / jb.W;
    jb.tw = tw;
    atomic_init(&jb.oom, 0);
    run_parts(fenc_part, &jb, threads, pool_chunks(jb.ntiles, threads));
    return atomic_load(&jb.oom) ? BM_ERR_MEMORY : BM_OK;
}

static void fwht_mod(uint32_t *a, uint32_t n)
{
    for (uint32_t d = 1u; d < n; d <<= 1) {
        for (uint32_t r = 0u; r < n; r += 2u * d) {
            for (uint32_t i = r; i < r + d; i++) {
                const uint32_t x = a[i], y = a[i + d];
                uint32_t s = x + y;
                if (s >= G16_MOD) s -= G16_MOD;
                uint32_t t = x + G16_MOD - y;
                if (t >= G16_MOD) t -= G16_MOD;
                a[i] = s;
                a[i + d] = t;
            }
        }
    }
}

static const uint32_t *g16_log_walsh(uint32_t lg)
{
    pthread_mutex_lock(&g16_lw_lock);
    if (g16_lw[lg] == NULL) {
        const uint32_t n = 1u << lg;
        uint32_t *a = (uint32_t *)malloc((size_t)n * sizeof *a);
        if (a != NULL) {
            a[0] = 0u;
            for (uint32_t p = 1u; p < n; p++) a[p] = g16_log[p];
            fwht_mod(a, n);
            g16_lw[lg] = a;
        }
    }
    const uint32_t *r = g16_lw[lg];
    pthread_mutex_unlock(&g16_lw_lock);
    return r;
}

// Erasure locator exponents at every position p < n: for an erased position
// (real or one of the virtual parity slots [m, mp)) log prod_{q erased, q != p}
// (w_p + w_q), otherwise log prod_{q erased} (w_p + w_q). pos receives the
// position of each erased shard.
HIDDEN bm_status bm_coding_fft_locator(uint32_t k, uint32_t m,
                                       const uint32_t *erased,
                                       uint32_t n_erased, uint16_t *loc,
                                       uint32_t *pos)
{
    tables_init();
    const uint32_t mp = next_pow2(m);
    const uint32_t n = next_pow2(mp + k);
    const uint32_t lg = log2_u32(n);
    const uint32_t *lw = g16_log_walsh(lg);
    uint32_t *a = (uint32_t *)calloc(n, sizeof *a);
    if (lw == NULL || a == NULL) {
        free(a);
        return BM_ERR_MEMORY;
    }
    for (uint32_t q = 0u; q < n_erased; q++) {
        const uint32_t e = erased[q];
        pos[q] = e < k ? mp + e : e - k;
        a[pos[q]] = 1u;
    }
    for (uint32_t p = m; p < mp; p++) a[p] = 1u;
    fwht_mod(a, n);
    for (uint32_t p = 0u; p < n; p++) {
        a[p] = (uint32_t)(((uint64_t)a[p] * lw[p]) % G16_MOD);
    }
    fwht_mod(a, n);
    const uint64_t inv_n = (uint64_t)((1u << (16u - lg)) % G16_MOD);
    for (uint32_t p = 0u; p < n; p++) {
        loc[p] = (uint16_t)(((uint64_t)a[p] * inv_n) % G16_MOD);
    }
    free(a);
    return BM_OK;
}

typedef struct fdec_job {
    uint32_t k, m, mp, n, n_erased;
    uint64_t len;
    const uint8_t *shards;
    uint8_t *out;
    const uint8_t *alive;
    const uint32_t *pos;
    const uint32_t *need;
    uint8_t *mtab;
    uint8_t *otab;
    const uint16_t *loc;
    uint64_t c0, c1;
    size_t W;
    uint64_t ntiles;
    const uint8_t *tw;
    atomic_int oom;
} fdec_job;

static inline int64_t fft_slot(uint32_t p, uint32_t k, uint32_t m, uint32_t mp)
{
    if (p < m) return (int64_t)k + p;
    if (p >= mp && p < mp + k) return (int64_t)(p - mp);
    return -1;
}

static void fdec_tables_part(void *ctx, uint32_t idx, uint32_t chunks)
{
    fdec_job *jb = (fdec_job *)ctx;
    const uint32_t total = jb->n + jb->n_erased;
    const uint32_t lo = (uint32_t)((uint64_t)total * idx / chunks);
    const uint32_t hi = (uint32_t)((uint64_t)total * (idx + 1u) / chunks);
    for (uint32_t t = lo; t < hi; t++) {
        if (t < jb->n) {
            if (jb->alive[t] != 0u) {
                g16_build_tab(g16_exp[jb->loc[t]],
                              jb->mtab + (size_t)t * G16_TAB_BYTES);
            }
        } else {
            const uint32_t q = t - jb->n;
            const uint32_t l = jb->loc[jb->pos[q]];
            g16_build_tab(g16_exp[(G16_MOD - l) % G16_MOD],
                          jb->otab + (size_t)q * G16_TAB_BYTES);
        }
    }
}

static void fdec_tile(fdec_job *jb, uint64_t col, size_t w, uint8_t *work)
{
    const size_t W = jb->W;
    for (uint32_t p = 0u; p < jb->n; p++) {
        uint8_t *row = work + (size_t)p * W;
        if (jb->alive[p] == 0u) {
            memset(row, 0, W);
            continue;
        }
        const int64_t slot = fft_slot(p, jb->k, jb->m, jb->mp);
        g16_row_in(row, jb->shards + (uint64_t)slot * jb->len + col, w, W);
        g16_row_mul(row, W, jb->mtab + (size_t)p * G16_TAB_BYTES);
    }
    tile_ifft(work, W, jb->n, 0u, jb->mp + jb->k, jb->tw);
    tile_deriv(work, W, jb->n);
    tile_fft(work, W, jb->n, 0u, jb->mp + jb->k, jb->need, jb->tw);
    for (uint32_t q = 0u; q < jb->n_erased; q++) {
        uint8_t *row = work + (size_t)jb->pos[q] * W;
        g16_row_mul(row, W, jb->otab + (size_t)q * G16_TAB_BYTES);
        g16_row_out(jb->out + (uint64_t)q * jb->len + col, row, w);
    }
}

static void fdec_part(void *ctx, uint32_t idx, uint32_t chunks)
{
    fdec_job *jb = (fdec_job *)ctx;
    const uint64_t t0 = jb->ntiles * idx / chunks;
    const uint64_t t1 = jb->ntiles * (idx + 1u) / chunks;
    if (t1 <= t0) return;
    uint8_t *s = scratch_get((size_t)jb->n * jb->W);
    if (s == NULL) {
        atomic_store(&jb->oom, 1);
        return;
    }
    for (uint64_t t = t0; t < t1; t++) {
        const uint64_t col = jb->c0 + t * jb->W;
        const uint64_t rem = jb->c1 - col;
        fdec_tile(jb, col, rem < jb->W ? (size_t)rem : jb->W, s);
    }
}

// Rebuilds the erased shards over stripe bytes [c0, c1) from the locator
// that bm_coding_fft_locator produced for the same erasure list.
HIDDEN bm_status bm_coding_cpu_fft_reconstruct_cols(
    uint32_t k, uint32_t m, uint64_t len, const uint8_t *shards,
    const uint32_t *erased, uint32_t n_erased, const uint16_t *loc,
    const uint32_t *pos, uint8_t *out, uint64_t c0, uint64_t c1,
    uint32_t threads)
{
    tables_init();
    if (c1 <= c0 || n_erased == 0u) return BM_OK;
    const uint32_t mp = next_pow2(m);
    const uint32_t n = next_pow2(mp + k);
    const uint8_t *tw = g16_twiddles(n);
    uint8_t *alive = (uint8_t *)calloc(n, 1u);
    uint32_t *need = (uint32_t *)calloc((size_t)n + 1u, sizeof *need);
    uint8_t *mtab = (uint8_t *)malloc((size_t)n * G16_TAB_BYTES);
    uint8_t *otab = (uint8_t *)malloc((size_t)n_erased * G16_TAB_BYTES);
    bm_status st = BM_OK;
    if (tw == NULL || alive == NULL || need == NULL || mtab == NULL ||
        otab == NULL) {
        st = BM_ERR_MEMORY;
        goto done;
    }
    for (uint32_t p = 0u; p < n; p++) alive[p] = fft_slot(p, k, m, mp) >= 0;
    for (uint32_t q = 0u; q < n_erased; q++) {
        alive[pos[q]] = 0u;
        need[pos[q] + 1u] = 1u;
    }
    (void)erased;
    for (uint32_t p = 0u; p < n; p++) need[p + 1u] += need[p];

    fdec_job jb;
    jb.k = k;
    jb.m = m;
    jb.mp = mp;
    jb.n = n;
    jb.n_erased = n_erased;
    jb.len = len;
    jb.shards = shards;
    jb.out = out;
    jb.alive = alive;
    jb.pos = pos;
    jb.need = need;
    jb.mtab = mtab;
    jb.otab = otab;
    jb.loc = loc;
    jb.c0 = c0;
    jb.c1 = c1;
    jb.W = fft_tile_width(n, c1 - c0);
    jb.ntiles = (c1 - c0 + jb.W - 1u) / jb.W;
    jb.tw = tw;
    atomic_init(&jb.oom, 0);
    run_parts(fdec_tables_part, &jb, threads,
              pool_chunks((n + n_erased + 255u) / 256u, threads));
    run_parts(fdec_part, &jb, threads, pool_chunks(jb.ntiles, threads));
    if (atomic_load(&jb.oom)) st = BM_ERR_MEMORY;
done:
    free(alive);
    free(need);
    free(mtab);
    free(otab);
    return st;
}

// ---------------------------------------------------------------------------
// Batched RS(n, k) errors-and-erasures decoding
// ---------------------------------------------------------------------------

// Syndromes S_1..S_nsym of 16 codewords held transposed (T[i][j] is byte i
// of codeword j).
static void rsd_syndromes16(const uint8_t *T, uint32_t n, uint32_t nsym,
                            uint8_t *S)
{
    const uint8x16_t m4 = vdupq_n_u8(15u);
    uint32_t j = 1u;
    for (; j + 3u <= nsym; j += 4u) {
        uint8x16_t tl[4], th[4], a[4];
        for (int q = 0; q < 4; q++) {
            const uint8_t *t = g8_nib[g8_exp[j + (uint32_t)q]];
            tl[q] = vld1q_u8(t);
            th[q] = vld1q_u8(t + 16);
            a[q] = vdupq_n_u8(0u);
        }
        for (uint32_t i = 0u; i < n; i++) {
            const uint8x16_t x = vld1q_u8(T + 16u * i);
            for (int q = 0; q < 4; q++) {
                a[q] = veor3q_u8(vqtbl1q_u8(tl[q], vandq_u8(a[q], m4)),
                                 vqtbl1q_u8(th[q], vshrq_n_u8(a[q], 4)), x);
            }
        }
        for (int q = 0; q < 4; q++) vst1q_u8(S + 16u * (j - 1u + (uint32_t)q), a[q]);
    }
    for (; j <= nsym; j++) {
        const uint8_t *t = g8_nib[g8_exp[j]];
        const uint8x16_t tl = vld1q_u8(t), th = vld1q_u8(t + 16);
        uint8x16_t a = vdupq_n_u8(0u);
        for (uint32_t i = 0u; i < n; i++) {
            a = veor3q_u8(vqtbl1q_u8(tl, vandq_u8(a, m4)),
                          vqtbl1q_u8(th, vshrq_n_u8(a, 4)), vld1q_u8(T + 16u * i));
        }
        vst1q_u8(S + 16u * (j - 1u), a);
    }
}

// Positions p in [0, n) with lam(alpha^-p) == 0, ascending.
static uint32_t rsd_chien(const uint8_t *lam, uint32_t L, uint32_t n,
                          uint8_t *roots)
{
    const uint8x16_t m4 = vdupq_n_u8(15u);
    uint32_t cnt = 0u;
    for (uint32_t blk = 0u; blk * 16u < n; blk++) {
        uint8x16_t acc = vdupq_n_u8(lam[0]);
        for (uint32_t c = 1u; c <= L; c++) {
            if (lam[c] == 0u) continue;
            const uint8_t *t = g8_nib[lam[c]];
            const uint8x16_t v = vld1q_u8(g8_chien[c][blk]);
            acc = veor3q_u8(acc, vqtbl1q_u8(vld1q_u8(t), vandq_u8(v, m4)),
                            vqtbl1q_u8(vld1q_u8(t + 16), vshrq_n_u8(v, 4)));
        }
        const uint8x16_t z = vceqzq_u8(acc);
        const uint64_t bits = vget_lane_u64(
            vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(z), 4)), 0);
        if (bits == 0u) continue;
        for (uint32_t l = 0u; l < 16u; l++) {
            const uint32_t p = blk * 16u + l;
            if (p < n && ((bits >> (4u * l)) & 0xFu) != 0u) roots[cnt++] = (uint8_t)p;
        }
    }
    return cnt;
}

// Decodes one codeword given its syndromes S[0..nsym) = S_1..S_nsym. Returns
// the number of bytes changed or -1; out always ends up holding the result.
static int32_t rsd_one(uint32_t n, uint32_t nsym, const uint8_t *r,
                       const uint8_t *msk, const uint8_t *S, uint8_t *out)
{
    if (out != r) memcpy(out, r, n);
    uint32_t s = 0u;
    uint8_t lam[256], B[256], T[256], om[256], roots[256], ev[256];
    if (msk != NULL) {
        for (uint32_t i = 0u; i < n; i++) s += msk[i] != 0u;
    }
    if (s > nsym) return -1;
    uint8_t any = 0u;
    for (uint32_t j = 0u; j < nsym; j++) any |= S[j];
    if (any == 0u) return 0;

    memset(lam, 0, sizeof lam);
    lam[0] = 1u;
    uint32_t deg = 0u;
    if (s != 0u) {
        for (uint32_t i = 0u; i < n; i++) {
            if (msk[i] == 0u) continue;
            const uint8_t X = g8_exp[n - 1u - i];
            for (uint32_t c = deg + 1u; c >= 1u; c--) lam[c] ^= g8_mul(X, lam[c - 1u]);
            deg++;
        }
    }
    memcpy(B, lam, sizeof B);
    uint32_t degB = deg;
    uint32_t L = s;
    for (uint32_t rr = s + 1u; rr <= nsym; rr++) {
        uint8_t delta = 0u;
        const uint32_t jmax = deg < rr - 1u ? deg : rr - 1u;
        for (uint32_t j = 0u; j <= jmax; j++) delta ^= g8_mul(lam[j], S[rr - j - 1u]);
        if (degB + 1u > 254u) return -1;
        if (delta == 0u) {
            memmove(B + 1, B, degB + 1u);
            B[0] = 0u;
            degB++;
            continue;
        }
        memcpy(T, lam, sizeof T);
        for (uint32_t c = 0u; c <= degB; c++) T[c + 1u] ^= g8_mul(delta, B[c]);
        uint32_t degT = deg > degB + 1u ? deg : degB + 1u;
        if (2u * L <= rr + s - 1u) {
            const uint8_t di = g8_inv[delta];
            for (uint32_t c = 0u; c <= deg; c++) B[c] = g8_mul(di, lam[c]);
            for (uint32_t c = deg + 1u; c < 256u; c++) B[c] = 0u;
            degB = deg;
            L = rr + s - L;
            if (2u * L > nsym + s) return -1;
        } else {
            memmove(B + 1, B, degB + 1u);
            B[0] = 0u;
            degB++;
        }
        while (degT > 0u && T[degT] == 0u) degT--;
        memcpy(lam, T, sizeof lam);
        deg = degT;
    }
    if (deg != L) return -1;
    const uint32_t nr = rsd_chien(lam, L, n, roots);
    if (nr != L) return -1;

    for (uint32_t c = 0u; c < nsym; c++) {
        uint8_t acc = 0u;
        const uint32_t jmax = c < L ? c : L;
        for (uint32_t j = 0u; j <= jmax; j++) acc ^= g8_mul(lam[j], S[c - j]);
        om[c] = acc;
    }
    for (uint32_t q = 0u; q < nr; q++) {
        const uint32_t xi = (255u - roots[q]) % 255u;
        uint8_t num = 0u, den = 0u;
        uint32_t e = 0u;
        for (uint32_t c = 0u; c < nsym; c++) {
            if (om[c] != 0u) num ^= g8_exp[(uint32_t)g8_log[om[c]] + e];
            e += xi;
            if (e >= 255u) e -= 255u;
        }
        e = 0u;
        for (uint32_t c = 1u; c <= L; c += 2u) {
            if (lam[c] != 0u) den ^= g8_exp[(uint32_t)g8_log[lam[c]] + e];
            e += 2u * xi;
            e %= 255u;
        }
        if (den == 0u) return -1;
        ev[q] = num != 0u ? g8_exp[(uint32_t)g8_log[num] + 255u - g8_log[den]] : 0u;
    }
    for (uint32_t j = 1u; j <= nsym; j++) {
        uint8_t acc = 0u;
        for (uint32_t q = 0u; q < nr; q++) {
            if (ev[q] == 0u) continue;
            acc ^= g8_exp[((uint32_t)g8_log[ev[q]] + (j * roots[q]) % 255u)];
        }
        if (acc != S[j - 1u]) return -1;
    }
    int32_t changed = 0;
    for (uint32_t q = 0u; q < nr; q++) {
        if (ev[q] == 0u) continue;
        out[n - 1u - roots[q]] ^= ev[q];
        changed++;
    }
    return changed;
}

typedef struct rsd_job {
    uint32_t n, nsym;
    const uint8_t *in;
    const uint8_t *mask;
    uint8_t *out;
    int32_t *corrected;
    uint64_t b0, b1;
    atomic_uint_fast64_t failed;
} rsd_job;

static void rsd_part(void *ctx, uint32_t idx, uint32_t chunks)
{
    rsd_job *jb = (rsd_job *)ctx;
    const uint64_t groups = (jb->b1 - jb->b0 + 15u) / 16u;
    const uint64_t g0 = groups * idx / chunks, g1 = groups * (idx + 1u) / chunks;
    uint8_t T[256 * 16], S[256 * 16], sy[256];
    uint64_t fails = 0u;
    for (uint64_t g = g0; g < g1; g++) {
        const uint64_t b = jb->b0 + g * 16u;
        const uint32_t G = jb->b1 - b < 16u ? (uint32_t)(jb->b1 - b) : 16u;
        memset(T, 0, (size_t)jb->n * 16u);
        for (uint32_t l = 0u; l < G; l++) {
            const uint8_t *cw = jb->in + (b + l) * jb->n;
            for (uint32_t i = 0u; i < jb->n; i++) T[16u * i + l] = cw[i];
        }
        rsd_syndromes16(T, jb->n, jb->nsym, S);
        for (uint32_t l = 0u; l < G; l++) {
            for (uint32_t j = 0u; j < jb->nsym; j++) sy[j] = S[16u * j + l];
            const uint64_t cb = b + l;
            const int32_t rc = rsd_one(
                jb->n, jb->nsym, jb->in + cb * jb->n,
                jb->mask != NULL ? jb->mask + cb * jb->n : NULL, sy,
                jb->out + cb * jb->n);
            if (jb->corrected != NULL) jb->corrected[cb] = rc;
            fails += rc < 0;
        }
    }
    if (fails != 0u) atomic_fetch_add(&jb->failed, fails);
}

// Decodes codewords [b0, b1) of the batch; returns how many failed.
HIDDEN uint64_t bm_coding_cpu_rs_decode_range(uint32_t n, uint32_t k,
                                              const uint8_t *in,
                                              const uint8_t *mask, uint8_t *out,
                                              int32_t *corrected, uint64_t b0,
                                              uint64_t b1, uint32_t threads)
{
    tables_init();
    if (b1 <= b0) return 0u;
    rsd_job jb;
    jb.n = n;
    jb.nsym = n - k;
    jb.in = in;
    jb.mask = mask;
    jb.out = out;
    jb.corrected = corrected;
    jb.b0 = b0;
    jb.b1 = b1;
    atomic_init(&jb.failed, 0u);
    run_parts(rsd_part, &jb, threads, pool_chunks((b1 - b0 + 15u) / 16u, threads));
    return (uint64_t)atomic_load(&jb.failed);
}

// ---------------------------------------------------------------------------
// Batched RLNC solve
// ---------------------------------------------------------------------------

typedef struct rlnc_job {
    uint32_t k;
    uint64_t len;
    const uint8_t *coef;
    const uint8_t *payload;
    uint8_t *out;
    uint32_t *rank;
    uint64_t b0;
    uint64_t parts;
    uint64_t items;
    atomic_uint_fast64_t deficient;
} rlnc_job;

static void rlnc_part(void *ctx, uint32_t idx, uint32_t chunks)
{
    rlnc_job *jb = (rlnc_job *)ctx;
    const uint32_t k = jb->k;
    const uint64_t i0 = jb->items * idx / chunks, i1 = jb->items * (idx + 1u) / chunks;
    uint8_t aug[64 * 128], inv[64 * 64];
    const uint8_t *in[64];
    uint8_t *outp[64];
    uint64_t cur = UINT64_MAX;
    uint32_t rank = 0u;
    uint64_t bad = 0u;
    for (uint64_t it = i0; it < i1; it++) {
        const uint64_t b = jb->b0 + it / jb->parts;
        const uint64_t part = it % jb->parts;
        if (b != cur) {
            cur = b;
            rank = g8_invert_into(k, jb->coef + b * k * k, inv, aug);
            for (uint32_t j = 0u; j < k; j++) {
                in[j] = jb->payload + (b * k + j) * jb->len;
                outp[j] = jb->out + (b * k + j) * jb->len;
            }
        }
        if (part == 0u) {
            if (jb->rank != NULL) jb->rank[b] = rank;
            bad += rank < k;
        }
        uint64_t c0 = (jb->len * part / jb->parts) & ~(uint64_t)(MM_COL_ALIGN - 1u);
        uint64_t c1 = part + 1u == jb->parts
                          ? jb->len
                          : (jb->len * (part + 1u) / jb->parts) &
                                ~(uint64_t)(MM_COL_ALIGN - 1u);
        if (c1 <= c0) continue;
        if (rank < k) {
            for (uint32_t j = 0u; j < k; j++) memset(outp[j] + c0, 0, (size_t)(c1 - c0));
        } else {
            g8_mm_block(k, k, inv, in, outp, (size_t)c0, (size_t)c1);
        }
    }
    if (bad != 0u) atomic_fetch_add(&jb->deficient, bad);
}

// Solves blocks [b0, b1); returns how many were rank-deficient.
HIDDEN uint64_t bm_coding_cpu_rlnc_range(uint32_t k, uint64_t len,
                                         const uint8_t *coef,
                                         const uint8_t *payload, uint8_t *out,
                                         uint32_t *rank, uint64_t b0,
                                         uint64_t b1, uint32_t threads)
{
    tables_init();
    if (b1 <= b0) return 0u;
    rlnc_job jb;
    jb.k = k;
    jb.len = len;
    jb.coef = coef;
    jb.payload = payload;
    jb.out = out;
    jb.rank = rank;
    jb.b0 = b0;
    const uint64_t nb = b1 - b0;
    uint64_t parts = 1u;
    if (nb < (uint64_t)threads * 2u) {
        parts = ((uint64_t)threads * 2u + nb - 1u) / nb;
        const uint64_t by_len = len / MM_MIN_PART + 1u;
        if (parts > by_len) parts = by_len;
    }
    jb.parts = parts;
    jb.items = nb * parts;
    atomic_init(&jb.deficient, 0u);
    run_parts(rlnc_part, &jb, threads, pool_chunks(jb.items, threads));
    return (uint64_t)atomic_load(&jb.deficient);
}

// ---------------------------------------------------------------------------
// Public helpers
// ---------------------------------------------------------------------------

bm_status bm_coding_params_check(const bm_coding_params *params)
{
    if (params == NULL) return BM_OK;
    if (params->threads > BM_CODING_MAX_THREADS || params->flags != 0u) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

uint8_t bm_coding_gf8_mul(uint8_t a, uint8_t b)
{
    tables_init();
    return g8_mul(a, b);
}

uint8_t bm_coding_gf8_inv(uint8_t a)
{
    tables_init();
    return g8_inv[a];
}

bm_status bm_coding_gf8_invert(uint32_t n, const uint8_t *a, uint8_t *inv,
                               uint32_t *rank_out)
{
    if (a == NULL || inv == NULL) return BM_ERR_ARG;
    if (n == 0u || n > 255u) return BM_ERR_RANGE;
    tables_init();
    uint8_t *aug = (uint8_t *)malloc((size_t)n * n * 2u);
    uint8_t *tmp = (uint8_t *)malloc((size_t)n * n);
    if (aug == NULL || tmp == NULL) {
        free(aug);
        free(tmp);
        return BM_ERR_MEMORY;
    }
    const uint32_t rank = g8_invert_into(n, a, tmp, aug);
    if (rank == n) {
        memcpy(inv, tmp, (size_t)n * n);
    } else {
        memset(inv, 0, (size_t)n * n);
    }
    free(aug);
    free(tmp);
    if (rank_out != NULL) *rank_out = rank;
    return rank == n ? BM_OK : BM_ERR_RANGE;
}

bm_status bm_coding_rs_matrix_u8(uint32_t k, uint32_t m, uint8_t *out)
{
    if (out == NULL) return BM_ERR_ARG;
    if (k == 0u || m == 0u || (uint64_t)k + m > BM_CODING_RS_MAX_SHARDS) {
        return BM_ERR_RANGE;
    }
    tables_init();
    rs_cauchy(k, m, out);
    return BM_OK;
}

uint16_t bm_coding_gf16_poly_mul(uint16_t a, uint16_t b)
{
    tables_init();
    return g16_pmul(a, b);
}

void bm_coding_gf16_cantor_basis(uint16_t basis[16])
{
    tables_init();
    if (basis != NULL) memcpy(basis, g16_basis, sizeof g16_basis);
}

uint16_t bm_coding_gf16_to_poly(uint16_t cantor)
{
    tables_init();
    return g16_c2p[cantor];
}

uint16_t bm_coding_gf16_from_poly(uint16_t poly)
{
    tables_init();
    return g16_p2c[poly];
}

uint16_t bm_coding_gf16_mul(uint16_t a, uint16_t b)
{
    tables_init();
    return g16_mul(a, b);
}

bm_status bm_coding_fft_rs_layout(uint32_t k, uint32_t m, uint32_t *m_pow,
                                  uint32_t *n_points)
{
    if (k == 0u || m == 0u || k > BM_CODING_FFT_MAX_POINTS ||
        m > BM_CODING_FFT_MAX_POINTS) {
        return BM_ERR_RANGE;
    }
    const uint32_t mp = next_pow2(m);
    if ((uint64_t)mp + k > BM_CODING_FFT_MAX_POINTS) return BM_ERR_RANGE;
    if (m_pow != NULL) *m_pow = mp;
    if (n_points != NULL) *n_points = next_pow2(mp + k);
    return BM_OK;
}

bm_status bm_coding_gf16_fft(uint16_t *data, uint32_t n, uint32_t pos_base,
                             int inverse)
{
    if (data == NULL) return BM_ERR_ARG;
    if (n == 0u || n > BM_CODING_FFT_MAX_POINTS || (n & (n - 1u)) != 0u ||
        pos_base % n != 0u || (uint64_t)pos_base + n > BM_CODING_FFT_MAX_POINTS) {
        return BM_ERR_RANGE;
    }
    tables_init();
    const uint32_t lg = log2_u32(n);
    for (uint32_t s = 0u; s < lg; s++) {
        const uint32_t i = inverse ? s : lg - 1u - s;
        const uint32_t d = 1u << i;
        for (uint32_t r = 0u; r < n; r += 2u * d) {
            const uint16_t c = (uint16_t)((pos_base + r) >> i);
            for (uint32_t q = r; q < r + d; q++) {
                if (inverse) {
                    data[q + d] ^= data[q];
                    data[q] ^= g16_mul(c, data[q + d]);
                } else {
                    data[q] ^= g16_mul(c, data[q + d]);
                    data[q + d] ^= data[q];
                }
            }
        }
    }
    return BM_OK;
}

bm_status bm_coding_rs_codeword_u8(uint32_t n, uint32_t k, const uint8_t *msg,
                                   uint8_t *codeword)
{
    if (msg == NULL || codeword == NULL) return BM_ERR_ARG;
    if (k == 0u || n <= k || n > BM_CODING_DECODE_MAX_N) return BM_ERR_RANGE;
    tables_init();
    const uint32_t nsym = n - k;
    uint8_t g[256], rem[256];
    memset(g, 0, sizeof g);
    g[0] = 1u;
    for (uint32_t j = 1u; j <= nsym; j++) {
        const uint8_t root = g8_exp[j];
        for (uint32_t c = j; c >= 1u; c--) g[c] = (uint8_t)(g[c - 1u] ^ g8_mul(root, g[c]));
        g[0] = g8_mul(root, g[0]);
    }
    memset(rem, 0, sizeof rem);
    for (uint32_t i = 0u; i < k; i++) {
        const uint8_t f = (uint8_t)(msg[i] ^ rem[nsym - 1u]);
        for (uint32_t c = nsym - 1u; c >= 1u; c--) rem[c] = (uint8_t)(rem[c - 1u] ^ g8_mul(f, g[c]));
        rem[0] = g8_mul(f, g[0]);
    }
    memmove(codeword, msg, k);
    for (uint32_t c = 0u; c < nsym; c++) codeword[k + c] = rem[nsym - 1u - c];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// CPU entry points
// ---------------------------------------------------------------------------

static bm_status check_erased(uint32_t total, const uint32_t *erased,
                              uint32_t n_erased)
{
    uint8_t seen[65536 / 8];
    memset(seen, 0, sizeof seen);
    for (uint32_t q = 0u; q < n_erased; q++) {
        const uint32_t e = erased[q];
        if (e >= total) return BM_ERR_RANGE;
        if ((seen[e >> 3] >> (e & 7u)) & 1u) return BM_ERR_RANGE;
        seen[e >> 3] |= (uint8_t)(1u << (e & 7u));
    }
    return BM_OK;
}

HIDDEN bm_status bm_coding_check_erased(uint32_t total, const uint32_t *erased,
                                        uint32_t n_erased)
{
    return check_erased(total, erased, n_erased);
}

bm_status bm_cpu_coding_rs_encode_u8(uint32_t k, uint32_t m, uint64_t len,
                                     const uint8_t *data, uint8_t *parity,
                                     const bm_coding_params *params)
{
    if (data == NULL || parity == NULL) return BM_ERR_ARG;
    bm_status st = bm_coding_params_check(params);
    if (st != BM_OK) return st;
    if (k == 0u || m == 0u || (uint64_t)k + m > BM_CODING_RS_MAX_SHARDS) {
        return BM_ERR_RANGE;
    }
    uint64_t in_b = 0u, out_b = 0u;
    if (mul_ovf(k, len, &in_b) || mul_ovf(m, len, &out_b)) return BM_ERR_RANGE;
    if (ptr_overlap(data, in_b, parity, out_b)) return BM_ERR_ARG;
    if (len == 0u) return BM_OK;
    tables_init();
    uint8_t mat[254 * 254];
    const uint8_t *in[255];
    uint8_t *out[255];
    rs_cauchy(k, m, mat);
    for (uint32_t j = 0u; j < k; j++) in[j] = data + (uint64_t)j * len;
    for (uint32_t i = 0u; i < m; i++) out[i] = parity + (uint64_t)i * len;
    bm_coding_cpu_gf8_mm(m, k, mat, in, out, 0u, len,
                         resolve_threads(params, in_b + out_b));
    return BM_OK;
}

bm_status bm_cpu_coding_rs_reconstruct_u8(uint32_t k, uint32_t m, uint64_t len,
                                          const uint8_t *shards,
                                          const uint32_t *erased,
                                          uint32_t n_erased, uint8_t *out,
                                          const bm_coding_params *params)
{
    if (shards == NULL || out == NULL || (erased == NULL && n_erased != 0u)) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_coding_params_check(params);
    if (st != BM_OK) return st;
    if (k == 0u || m == 0u || (uint64_t)k + m > BM_CODING_RS_MAX_SHARDS ||
        n_erased > m) {
        return BM_ERR_RANGE;
    }
    uint64_t in_b = 0u, out_b = 0u;
    if (mul_ovf((uint64_t)k + m, len, &in_b) || mul_ovf(n_erased, len, &out_b)) {
        return BM_ERR_RANGE;
    }
    if (ptr_overlap(shards, in_b, out, out_b)) return BM_ERR_ARG;
    st = check_erased(k + m, erased, n_erased);
    if (st != BM_OK || n_erased == 0u || len == 0u) return st;
    uint32_t src[255];
    uint8_t *mat = (uint8_t *)malloc((size_t)n_erased * k);
    if (mat == NULL) return BM_ERR_MEMORY;
    st = bm_coding_rs_recon_plan(k, m, erased, n_erased, src, mat);
    if (st == BM_OK) {
        const uint8_t *in[255];
        uint8_t *outp[255];
        for (uint32_t j = 0u; j < k; j++) in[j] = shards + (uint64_t)src[j] * len;
        for (uint32_t q = 0u; q < n_erased; q++) outp[q] = out + (uint64_t)q * len;
        bm_coding_cpu_gf8_mm(n_erased, k, mat, in, outp, 0u, len,
                             resolve_threads(params, (uint64_t)k * len + out_b));
    }
    free(mat);
    return st;
}

bm_status bm_cpu_coding_fft_rs_encode_u16(uint32_t k, uint32_t m, uint64_t len,
                                          const uint8_t *data, uint8_t *parity,
                                          const bm_coding_params *params)
{
    if (data == NULL || parity == NULL) return BM_ERR_ARG;
    bm_status st = bm_coding_params_check(params);
    if (st != BM_OK) return st;
    uint32_t mp = 0u, n = 0u;
    if (bm_coding_fft_rs_layout(k, m, &mp, &n) != BM_OK || (len & 1u) != 0u) {
        return BM_ERR_RANGE;
    }
    uint64_t in_b = 0u, out_b = 0u;
    if (mul_ovf(k, len, &in_b) || mul_ovf(m, len, &out_b)) return BM_ERR_RANGE;
    if (ptr_overlap(data, in_b, parity, out_b)) return BM_ERR_ARG;
    if (len == 0u) return BM_OK;
    uint64_t work = 0u;
    if (mul_ovf(in_b + out_b, log2_u32(n) + 1u, &work)) work = UINT64_MAX;
    return bm_coding_cpu_fft_encode_cols(k, m, len, data, parity, 0u, len,
                                         resolve_threads(params, work));
}

bm_status bm_cpu_coding_fft_rs_reconstruct_u16(
    uint32_t k, uint32_t m, uint64_t len, const uint8_t *shards,
    const uint32_t *erased, uint32_t n_erased, uint8_t *out,
    const bm_coding_params *params)
{
    if (shards == NULL || out == NULL || (erased == NULL && n_erased != 0u)) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_coding_params_check(params);
    if (st != BM_OK) return st;
    uint32_t mp = 0u, n = 0u;
    if (bm_coding_fft_rs_layout(k, m, &mp, &n) != BM_OK || (len & 1u) != 0u ||
        n_erased > m) {
        return BM_ERR_RANGE;
    }
    uint64_t in_b = 0u, out_b = 0u;
    if (mul_ovf((uint64_t)k + m, len, &in_b) || mul_ovf(n_erased, len, &out_b)) {
        return BM_ERR_RANGE;
    }
    if (ptr_overlap(shards, in_b, out, out_b)) return BM_ERR_ARG;
    st = check_erased(k + m, erased, n_erased);
    if (st != BM_OK || n_erased == 0u || len == 0u) return st;
    uint16_t *loc = (uint16_t *)malloc((size_t)n * sizeof *loc);
    uint32_t *pos = (uint32_t *)malloc((size_t)n_erased * sizeof *pos);
    if (loc == NULL || pos == NULL) {
        free(loc);
        free(pos);
        return BM_ERR_MEMORY;
    }
    st = bm_coding_fft_locator(k, m, erased, n_erased, loc, pos);
    if (st == BM_OK) {
        uint64_t work = 0u;
        if (mul_ovf((uint64_t)n * len, 2u * log2_u32(n) + 2u, &work)) work = UINT64_MAX;
        st = bm_coding_cpu_fft_reconstruct_cols(k, m, len, shards, erased,
                                                n_erased, loc, pos, out, 0u,
                                                len, resolve_threads(params, work));
    }
    free(loc);
    free(pos);
    return st;
}

bm_status bm_cpu_coding_rs_decode_errors_u8(uint32_t n, uint32_t k,
                                            uint64_t batch, const uint8_t *in,
                                            const uint8_t *erasure_mask,
                                            uint8_t *out, int32_t *corrected,
                                            const bm_coding_params *params)
{
    if (in == NULL || out == NULL) return BM_ERR_ARG;
    bm_status st = bm_coding_params_check(params);
    if (st != BM_OK) return st;
    if (k == 0u || n <= k || n > BM_CODING_DECODE_MAX_N) return BM_ERR_RANGE;
    uint64_t bytes = 0u, cbytes = 0u;
    if (mul_ovf(batch, n, &bytes) || mul_ovf(batch, 4u, &cbytes)) return BM_ERR_RANGE;
    if ((in != out && ptr_overlap(in, bytes, out, bytes)) ||
        ptr_overlap(erasure_mask, bytes, out, bytes) ||
        ptr_overlap(corrected, cbytes, out, bytes) ||
        ptr_overlap(corrected, cbytes, in, bytes) ||
        ptr_overlap(corrected, cbytes, erasure_mask, bytes)) {
        return BM_ERR_ARG;
    }
    if (batch == 0u) return BM_OK;
    uint64_t work = 0u;
    if (mul_ovf(bytes, 8u * (n - k), &work)) work = UINT64_MAX;
    const uint64_t failed = bm_coding_cpu_rs_decode_range(
        n, k, in, erasure_mask, out, corrected, 0u, batch,
        resolve_threads(params, work));
    return (corrected == NULL && failed != 0u) ? BM_ERR_RANGE : BM_OK;
}

bm_status bm_cpu_coding_rlnc_solve_u8(uint32_t k, uint64_t len, uint64_t batch,
                                      const uint8_t *coef,
                                      const uint8_t *payload, uint8_t *out,
                                      uint32_t *rank_out,
                                      const bm_coding_params *params)
{
    if (coef == NULL || payload == NULL || out == NULL) return BM_ERR_ARG;
    bm_status st = bm_coding_params_check(params);
    if (st != BM_OK) return st;
    if (k == 0u || k > BM_CODING_RLNC_MAX_K) return BM_ERR_RANGE;
    uint64_t cbytes = 0u, pbytes = 0u, rbytes = 0u;
    if (mul_ovf(batch, (uint64_t)k * k, &cbytes) ||
        mul_ovf(batch, (uint64_t)k, &pbytes) || mul_ovf(pbytes, len, &pbytes) ||
        mul_ovf(batch, 4u, &rbytes)) {
        return BM_ERR_RANGE;
    }
    if (ptr_overlap(coef, cbytes, out, pbytes) ||
        ptr_overlap(payload, pbytes, out, pbytes) ||
        ptr_overlap(rank_out, rbytes, out, pbytes) ||
        ptr_overlap(rank_out, rbytes, coef, cbytes) ||
        ptr_overlap(rank_out, rbytes, payload, pbytes)) {
        return BM_ERR_ARG;
    }
    if (batch == 0u) return BM_OK;
    uint64_t work = 0u;
    if (mul_ovf(pbytes, k, &work)) work = UINT64_MAX;
    const uint64_t bad = bm_coding_cpu_rlnc_range(
        k, len, coef, payload, out, rank_out, 0u, batch,
        resolve_threads(params, work / 4u + cbytes * k));
    return (rank_out == NULL && bad != 0u) ? BM_ERR_RANGE : BM_OK;
}
