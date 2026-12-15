// SPDX-License-Identifier: Apache-2.0
#include <arm_acle.h>
#include <arm_neon.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/codec.h>

#include "sme_pool.h"

#define CODEC_SCRATCH_CAP_BYTES ((size_t)32u << 20)
#define CODEC_SCRATCH_SLOTS 2
#define CODEC_CRC32C_POLY 0x82F63B78u
#define CODEC_CRC32C_PAR_MIN ((size_t)65536u)
#define CODEC_BLAKE3_PAR_MIN_CHUNKS 8u
#define CODEC_BITPACK_PAR_MIN_BLOCKS 64u
#define CODEC_BSS_PAR_MIN_BYTES ((size_t)65536u)

#define CODEC_B3_CHUNK_START 1u
#define CODEC_B3_CHUNK_END 2u
#define CODEC_B3_PARENT 4u
#define CODEC_B3_ROOT 8u

#define CODEC_LZ4_HASH_LOG 12u
#define CODEC_LZ4_HASH_SIZE (1u << CODEC_LZ4_HASH_LOG)
#define CODEC_LZ4_MIN_MATCH 4u
#define CODEC_LZ4_MFLIMIT 12u
#define CODEC_LZ4_LASTLITERALS 5u
#define CODEC_LZ4_MAX_DIST 65535u

// ---------------------------------------------------------------------------
// Core Detection, Overflow Helpers, & Bounded Thread-Safe Scratch Pool
// ---------------------------------------------------------------------------

static pthread_once_t g_codec_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_codec_pcores = 2u;

static void codec_detect_pcores(void)
{
    int raw = 0;
    size_t sz = sizeof raw;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &raw, &sz, NULL, 0) != 0 ||
        raw < 1) {
        g_codec_pcores = 2u;
        return;
    }
    uint32_t c = (uint32_t)raw;
    if (c > BM_CODEC_MAX_THREADS) {
        c = BM_CODEC_MAX_THREADS;
    }
    g_codec_pcores = c;
}

static uint32_t codec_pcores(void)
{
    pthread_once(&g_codec_pcores_once, codec_detect_pcores);
    return g_codec_pcores;
}

static uint32_t codec_resolve_threads(uint32_t requested)
{
    const uint32_t pc = codec_pcores();
    if (requested == 0u) {
        return pc;
    }
    return requested < pc ? requested : pc;
}

static inline size_t codec_align_up(size_t x, size_t a)
{
    return (x + a - 1u) & ~(a - 1u);
}

static inline int codec_mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline int codec_ranges_overlap(const void *a, size_t a_bytes,
                                       const void *b, size_t b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) {
        return 0;
    }
    const uintptr_t a0 = (uintptr_t)a;
    const uintptr_t b0 = (uintptr_t)b;
    return a0 < b0 + b_bytes && b0 < a0 + a_bytes;
}

static inline uint16_t codec_load16(const uint8_t *p)
{
    uint16_t v;
    memcpy(&v, p, sizeof v);
    return v;
}

static inline uint32_t codec_load32(const uint8_t *p)
{
    uint32_t v;
    memcpy(&v, p, sizeof v);
    return v;
}

static inline uint64_t codec_load64(const uint8_t *p)
{
    uint64_t v;
    memcpy(&v, p, sizeof v);
    return v;
}

static inline void codec_store16(uint8_t *p, uint16_t v)
{
    memcpy(p, &v, sizeof v);
}

static inline void codec_store32(uint8_t *p, uint32_t v)
{
    memcpy(p, &v, sizeof v);
}

typedef struct codec_scratch_slot {
    void *ptr;
    size_t bytes;
} codec_scratch_slot;

static pthread_mutex_t g_codec_scratch_mu = PTHREAD_MUTEX_INITIALIZER;
static codec_scratch_slot g_codec_scratch[CODEC_SCRATCH_SLOTS];

static void *codec_scratch_acquire(size_t need, size_t *out_bytes)
{
    const size_t cap = codec_align_up(need > 0u ? need : 128u, 128u);
    if (cap <= CODEC_SCRATCH_CAP_BYTES &&
        pthread_mutex_trylock(&g_codec_scratch_mu) == 0) {
        int best = -1;
        for (int i = 0; i < CODEC_SCRATCH_SLOTS; i++) {
            if (g_codec_scratch[i].ptr != NULL &&
                g_codec_scratch[i].bytes >= cap) {
                if (best < 0 ||
                    g_codec_scratch[i].bytes < g_codec_scratch[best].bytes) {
                    best = i;
                }
            }
        }
        if (best >= 0) {
            void *p = g_codec_scratch[best].ptr;
            *out_bytes = g_codec_scratch[best].bytes;
            g_codec_scratch[best].ptr = NULL;
            g_codec_scratch[best].bytes = 0u;
            pthread_mutex_unlock(&g_codec_scratch_mu);
            return p;
        }
        pthread_mutex_unlock(&g_codec_scratch_mu);
    }
    void *raw = NULL;
    if (posix_memalign(&raw, 128u, cap) != 0) {
        *out_bytes = 0u;
        return NULL;
    }
    *out_bytes = cap;
    return raw;
}

static void codec_scratch_release(void *ptr, size_t bytes)
{
    if (ptr == NULL) {
        return;
    }
    void *evict = ptr;
    if (bytes <= CODEC_SCRATCH_CAP_BYTES &&
        pthread_mutex_trylock(&g_codec_scratch_mu) == 0) {
        size_t total = 0u;
        int empty = -1;
        int smallest = 0;
        for (int i = 0; i < CODEC_SCRATCH_SLOTS; i++) {
            total += g_codec_scratch[i].bytes;
            if (g_codec_scratch[i].ptr == NULL && empty < 0) {
                empty = i;
            }
            if (g_codec_scratch[i].bytes < g_codec_scratch[smallest].bytes) {
                smallest = i;
            }
        }
        if (empty >= 0 && total + bytes <= CODEC_SCRATCH_CAP_BYTES) {
            g_codec_scratch[empty].ptr = ptr;
            g_codec_scratch[empty].bytes = bytes;
            evict = NULL;
        } else if (empty < 0 && bytes > g_codec_scratch[smallest].bytes &&
                   (total - g_codec_scratch[smallest].bytes + bytes) <=
                       CODEC_SCRATCH_CAP_BYTES) {
            evict = g_codec_scratch[smallest].ptr;
            g_codec_scratch[smallest].ptr = ptr;
            g_codec_scratch[smallest].bytes = bytes;
        }
        pthread_mutex_unlock(&g_codec_scratch_mu);
    }
    free(evict);
}

__attribute__((destructor)) static void codec_scratch_fini(void)
{
    pthread_mutex_lock(&g_codec_scratch_mu);
    for (int i = 0; i < CODEC_SCRATCH_SLOTS; i++) {
        free(g_codec_scratch[i].ptr);
        g_codec_scratch[i].ptr = NULL;
        g_codec_scratch[i].bytes = 0u;
    }
    pthread_mutex_unlock(&g_codec_scratch_mu);
}

// ---------------------------------------------------------------------------
// Public Validators & Sizing Helpers
// ---------------------------------------------------------------------------

bm_status bm_codec_params_check(const bm_codec_params *params)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (params->threads > BM_CODEC_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (params->flags != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

uint32_t bm_codec_lz4_chunk_bound(uint32_t chunk_size)
{
    if (chunk_size < BM_CODEC_LZ4_MIN_CHUNK_BYTES ||
        chunk_size > BM_CODEC_LZ4_MAX_CHUNK_BYTES) {
        return 0u;
    }
    return chunk_size + (chunk_size / 255u) + 16u;
}

uint32_t bm_codec_lz4_slot_stride(uint32_t chunk_size)
{
    const uint32_t b = bm_codec_lz4_chunk_bound(chunk_size);
    if (b == 0u) {
        return 0u;
    }
    return (b + 127u) & ~127u;
}

bm_status bm_codec_lz4_desc_init(uint64_t raw_bytes, uint32_t chunk_size,
                                 bm_codec_lz4_desc *out)
{
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t cs =
        (chunk_size == 0u) ? BM_CODEC_LZ4_DEFAULT_CHUNK_BYTES : chunk_size;
    if (cs < BM_CODEC_LZ4_MIN_CHUNK_BYTES ||
        cs > BM_CODEC_LZ4_MAX_CHUNK_BYTES) {
        return BM_ERR_ARG;
    }
    uint64_t nc64 = 0ull;
    if (raw_bytes > 0ull) {
        nc64 = (raw_bytes - 1ull) / (uint64_t)cs + 1ull;
        if (nc64 > (uint64_t)UINT32_MAX) {
            return BM_ERR_RANGE;
        }
    }
    const uint32_t stride = bm_codec_lz4_slot_stride(cs);
    uint64_t max_bytes = 0ull;
    if (codec_mul_u64_ovf(nc64, (uint64_t)stride, &max_bytes)) {
        return BM_ERR_RANGE;
    }
    out->raw_bytes = raw_bytes;
    out->chunk_size = cs;
    out->n_chunks = (uint32_t)nc64;
    out->slot_stride = stride;
    out->flags = 0u;
    return BM_OK;
}

bm_status bm_codec_lz4_desc_check(const bm_codec_lz4_desc *desc)
{
    if (desc == NULL || desc->flags != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->chunk_size < BM_CODEC_LZ4_MIN_CHUNK_BYTES ||
        desc->chunk_size > BM_CODEC_LZ4_MAX_CHUNK_BYTES) {
        return BM_ERR_ARG;
    }
    const uint64_t expect_nc =
        (desc->raw_bytes == 0ull)
            ? 0ull
            : ((desc->raw_bytes - 1ull) / (uint64_t)desc->chunk_size + 1ull);
    if (expect_nc > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    if ((uint64_t)desc->n_chunks != expect_nc) {
        return BM_ERR_ARG;
    }
    const uint32_t min_stride = bm_codec_lz4_chunk_bound(desc->chunk_size);
    if (desc->slot_stride < min_stride) {
        return BM_ERR_ARG;
    }
    uint64_t tmp = 0ull;
    if (codec_mul_u64_ovf((uint64_t)desc->n_chunks, (uint64_t)desc->slot_stride,
                          &tmp)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

uint64_t bm_codec_lz4_max_comp_bytes(const bm_codec_lz4_desc *desc)
{
    if (bm_codec_lz4_desc_check(desc) != BM_OK) {
        return 0ull;
    }
    return (uint64_t)desc->n_chunks * (uint64_t)desc->slot_stride;
}

uint64_t bm_codec_bitpack_bytes(uint64_t n_elems, uint32_t bit_width)
{
    if (bit_width == 0u || bit_width > BM_CODEC_BITPACK_MAX_WIDTH) {
        return 0ull;
    }
    if (n_elems == 0ull) {
        return 0ull;
    }
    const uint64_t n_blocks =
        (n_elems - 1ull) / (uint64_t)BM_CODEC_BITPACK_BLOCK + 1ull;
    uint64_t out = 0ull;
    if (codec_mul_u64_ovf(n_blocks, (uint64_t)bit_width * 16ull, &out)) {
        return 0ull;
    }
    return out;
}

uint64_t bm_codec_delta_for_blocks(uint64_t n_elems)
{
    if (n_elems == 0ull) {
        return 0ull;
    }
    return (n_elems - 1ull) / (uint64_t)BM_CODEC_BITPACK_BLOCK + 1ull;
}

uint64_t bm_codec_delta_for_max_payload_bytes(uint64_t n_elems)
{
    const uint64_t nb = bm_codec_delta_for_blocks(n_elems);
    uint64_t out = 0ull;
    if (codec_mul_u64_ovf(nb, 512ull, &out)) {
        return 0ull;
    }
    return out;
}

// ---------------------------------------------------------------------------
// 1. Exact Parallel Castagnoli CRC32C (ARMv8.1 __crc32cd + GF(2) Combine)
// ---------------------------------------------------------------------------

static inline uint32_t gf2_mat_vec(const uint32_t mat[32], uint32_t vec)
{
    uint32_t sum = 0u;
    int idx = 0;
    while (vec != 0u) {
        if ((vec & 1u) != 0u) {
            sum ^= mat[idx];
        }
        vec >>= 1;
        idx++;
    }
    return sum;
}

static void gf2_mat_square(uint32_t square[32], const uint32_t mat[32])
{
    for (int i = 0; i < 32; i++) {
        square[i] = gf2_mat_vec(mat, mat[i]);
    }
}

static inline uint32_t crc32c_shift_bytes(uint32_t crc, uint64_t len_bytes)
{
    if (len_bytes == 0ull || crc == 0u) {
        return crc;
    }
    uint32_t odd[32];
    uint32_t even[32];
    odd[0] = CODEC_CRC32C_POLY;
    for (int i = 1; i < 32; i++) {
        odd[i] = 1u << (i - 1);
    }
    gf2_mat_square(even, odd);
    gf2_mat_square(odd, even);
    uint64_t rem = len_bytes;
    while (rem != 0ull) {
        gf2_mat_square(even, odd);
        if ((rem & 1ull) != 0ull) {
            crc = gf2_mat_vec(even, crc);
        }
        rem >>= 1;
        if (rem == 0ull) {
            break;
        }
        gf2_mat_square(odd, even);
        if ((rem & 1ull) != 0ull) {
            crc = gf2_mat_vec(odd, crc);
        }
        rem >>= 1;
    }
    return crc;
}

uint32_t bm_codec_crc32c_combine(uint32_t crc1, uint32_t crc2, uint64_t len2)
{
    if (len2 == 0ull) {
        return crc1;
    }
    return crc32c_shift_bytes(crc1, len2) ^ crc2;
}

#if defined(__ARM_FEATURE_CRYPTO)
static inline uint64x2_t crc32c_pmull_fold(uint64x2_t v, uint64x2_t dst,
                                           poly64x2_t k)
{
    uint64x2_t lo = vreinterpretq_u64_p128(
        vmull_p64(vgetq_lane_p64(vreinterpretq_p64_u64(v), 0),
                  vgetq_lane_p64(k, 0)));
    uint64x2_t hi = vreinterpretq_u64_p128(
        vmull_high_p64(vreinterpretq_p64_u64(v), k));
#if defined(__ARM_FEATURE_SHA3)
    return veor3q_u64(dst, lo, hi);
#else
    return veorq_u64(veorq_u64(dst, lo), hi);
#endif
}
#endif

static uint32_t crc32c_hw_raw(uint32_t c, const uint8_t *p, size_t n)
{
    // Align to 16-byte boundary for peak NEON / PMULL load throughput.
    while (n > 0u && (((uintptr_t)p) & 15u) != 0u) {
        c = __crc32cb(c, *p++);
        n--;
    }

#if defined(__ARM_FEATURE_CRYPTO)
    // 8-way 128-bit NEON PMULL Castagnoli folding (128 bytes = 1 Apple Silicon
    // cache line per iteration). Exact GF(2) folding constants for Castagnoli
    // 0x1EDC6F41: 1024/960-bit stride for the 8-way main loop, then 512/448-bit
    // stride to fold 8 -> 4 vectors, finished with hardware __crc32cd.
    if (n >= 256u) {
        static const uint64_t kFold1024[2] = {0x6992cea2ull, 0x0d3b6092ull};
        static const uint64_t kFold512[2] = {0x740eef02ull, 0x9e4addf8ull};
        const poly64x2_t k1024 = vreinterpretq_p64_u64(vld1q_u64(kFold1024));
        const poly64x2_t k512 = vreinterpretq_p64_u64(vld1q_u64(kFold512));

        uint64x2_t v0 = vreinterpretq_u64_u8(vld1q_u8(p + 0u));
        uint64x2_t v1 = vreinterpretq_u64_u8(vld1q_u8(p + 16u));
        uint64x2_t v2 = vreinterpretq_u64_u8(vld1q_u8(p + 32u));
        uint64x2_t v3 = vreinterpretq_u64_u8(vld1q_u8(p + 48u));
        uint64x2_t v4 = vreinterpretq_u64_u8(vld1q_u8(p + 64u));
        uint64x2_t v5 = vreinterpretq_u64_u8(vld1q_u8(p + 80u));
        uint64x2_t v6 = vreinterpretq_u64_u8(vld1q_u8(p + 96u));
        uint64x2_t v7 = vreinterpretq_u64_u8(vld1q_u8(p + 112u));

        const uint64_t init_arr[2] = {(uint64_t)c, 0ull};
        v0 = veorq_u64(v0, vld1q_u64(init_arr));
        p += 128u;
        n -= 128u;

        while (n >= 128u) {
            v0 = crc32c_pmull_fold(
                v0, vreinterpretq_u64_u8(vld1q_u8(p + 0u)), k1024);
            v1 = crc32c_pmull_fold(
                v1, vreinterpretq_u64_u8(vld1q_u8(p + 16u)), k1024);
            v2 = crc32c_pmull_fold(
                v2, vreinterpretq_u64_u8(vld1q_u8(p + 32u)), k1024);
            v3 = crc32c_pmull_fold(
                v3, vreinterpretq_u64_u8(vld1q_u8(p + 48u)), k1024);
            v4 = crc32c_pmull_fold(
                v4, vreinterpretq_u64_u8(vld1q_u8(p + 64u)), k1024);
            v5 = crc32c_pmull_fold(
                v5, vreinterpretq_u64_u8(vld1q_u8(p + 80u)), k1024);
            v6 = crc32c_pmull_fold(
                v6, vreinterpretq_u64_u8(vld1q_u8(p + 96u)), k1024);
            v7 = crc32c_pmull_fold(
                v7, vreinterpretq_u64_u8(vld1q_u8(p + 112u)), k1024);
            p += 128u;
            n -= 128u;
        }

        v0 = crc32c_pmull_fold(v0, v4, k512);
        v1 = crc32c_pmull_fold(v1, v5, k512);
        v2 = crc32c_pmull_fold(v2, v6, k512);
        v3 = crc32c_pmull_fold(v3, v7, k512);

        c = __crc32cd(0u, vgetq_lane_u64(v0, 0));
        c = __crc32cd(c, vgetq_lane_u64(v0, 1));
        c = __crc32cd(c, vgetq_lane_u64(v1, 0));
        c = __crc32cd(c, vgetq_lane_u64(v1, 1));
        c = __crc32cd(c, vgetq_lane_u64(v2, 0));
        c = __crc32cd(c, vgetq_lane_u64(v2, 1));
        c = __crc32cd(c, vgetq_lane_u64(v3, 0));
        c = __crc32cd(c, vgetq_lane_u64(v3, 1));
    }
#endif

    while (n >= 32u) {
        c = __crc32cd(c, codec_load64(p));
        c = __crc32cd(c, codec_load64(p + 8u));
        c = __crc32cd(c, codec_load64(p + 16u));
        c = __crc32cd(c, codec_load64(p + 24u));
        p += 32u;
        n -= 32u;
    }
    while (n >= 8u) {
        c = __crc32cd(c, codec_load64(p));
        p += 8u;
        n -= 8u;
    }
    if (n >= 4u) {
        c = __crc32cw(c, codec_load32(p));
        p += 4u;
        n -= 4u;
    }
    if (n >= 2u) {
        c = __crc32ch(c, codec_load16(p));
        p += 2u;
        n -= 2u;
    }
    if (n > 0u) {
        c = __crc32cb(c, *p);
    }
    return c;
}

typedef struct crc32c_par_ctx {
    const uint8_t *data;
    size_t n_bytes;
    uint32_t init_crc;
    uint32_t parts;
    uint32_t part_crc[BM_CODEC_MAX_THREADS];
    size_t part_len[BM_CODEC_MAX_THREADS];
} crc32c_par_ctx;

static void crc32c_par_worker(void *arg, uint32_t idx)
{
    crc32c_par_ctx *ctx = (crc32c_par_ctx *)arg;
    const size_t lo = ((ctx->n_bytes * (size_t)idx) / (size_t)ctx->parts) &
                      ~(size_t)127u;
    const size_t hi =
        (idx + 1u == ctx->parts)
            ? ctx->n_bytes
            : (((ctx->n_bytes * (size_t)(idx + 1u)) / (size_t)ctx->parts) &
               ~(size_t)127u);
    const size_t len = (hi > lo) ? (hi - lo) : 0u;
    ctx->part_len[idx] = len;
    if (len == 0u) {
        ctx->part_crc[idx] = (idx == 0u) ? ctx->init_crc : 0u;
        return;
    }
    const uint32_t seed = (idx == 0u) ? ~ctx->init_crc : ~0u;
    ctx->part_crc[idx] = ~crc32c_hw_raw(seed, ctx->data + lo, len);
}

__attribute__((visibility("hidden"))) uint32_t
bm_cpu_codec_crc32c_slice(const uint8_t *data, size_t n_bytes,
                          uint32_t init_crc, uint32_t threads)
{
    if (n_bytes == 0u) {
        return init_crc;
    }
    const uint32_t nt = codec_resolve_threads(threads);
    if (nt <= 1u || n_bytes < CODEC_CRC32C_PAR_MIN) {
        return ~crc32c_hw_raw(~init_crc, data, n_bytes);
    }
    crc32c_par_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.data = data;
    ctx.n_bytes = n_bytes;
    ctx.init_crc = init_crc;
    ctx.parts = nt;
    bm_sme_pool_run(crc32c_par_worker, &ctx, nt);
    uint32_t acc = ctx.part_crc[0];
    for (uint32_t i = 1u; i < nt; i++) {
        if (ctx.part_len[i] > 0u) {
            acc = bm_codec_crc32c_combine(acc, ctx.part_crc[i],
                                          (uint64_t)ctx.part_len[i]);
        }
    }
    return acc;
}

bm_status bm_cpu_codec_crc32c(const void *data, size_t n_bytes,
                              uint32_t init_crc, uint32_t *crc_out,
                              const bm_codec_params *params)
{
    bm_status st = bm_codec_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (crc_out == NULL || (n_bytes > 0u && data == NULL)) {
        return BM_ERR_ARG;
    }
    const uint32_t req = (params != NULL) ? params->threads : 0u;
    *crc_out = bm_cpu_codec_crc32c_slice((const uint8_t *)data, n_bytes,
                                         init_crc, req);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 2. Exact Official BLAKE3-256 (10-Core 4-Way NEON SIMD + Exact Merkle Tree)
// ---------------------------------------------------------------------------

static const uint32_t kB3Iv[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};

static inline uint32_t b3_rotr32(uint32_t x, uint32_t n)
{
    return (x >> n) | (x << (32u - n));
}

#define B3_STEP_SCALAR(a, b, c, d, mx, my)                                     \
    do {                                                                       \
        a = a + b + (mx);                                                      \
        d = b3_rotr32(d ^ a, 16u);                                             \
        c = c + d;                                                             \
        b = b3_rotr32(b ^ c, 12u);                                             \
        a = a + b + (my);                                                      \
        d = b3_rotr32(d ^ a, 8u);                                              \
        c = c + d;                                                             \
        b = b3_rotr32(b ^ c, 7u);                                              \
    } while (0)

#define B3_PASS_SCALAR(x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12,  \
                       x13, x14, x15)                                          \
    do {                                                                       \
        B3_STEP_SCALAR(s0, s4, s8, s12, x0, x1);                               \
        B3_STEP_SCALAR(s1, s5, s9, s13, x2, x3);                               \
        B3_STEP_SCALAR(s2, s6, s10, s14, x4, x5);                              \
        B3_STEP_SCALAR(s3, s7, s11, s15, x6, x7);                              \
        B3_STEP_SCALAR(s0, s5, s10, s15, x8, x9);                              \
        B3_STEP_SCALAR(s1, s6, s11, s12, x10, x11);                            \
        B3_STEP_SCALAR(s2, s7, s8, s13, x12, x13);                             \
        B3_STEP_SCALAR(s3, s4, s9, s14, x14, x15);                             \
    } while (0)

static void b3_compress_scalar(const uint32_t cv[8], const uint32_t m[16],
                               uint64_t counter, uint32_t block_len,
                               uint32_t flags, uint32_t out_cv[8])
{
    uint32_t s0 = cv[0], s1 = cv[1], s2 = cv[2], s3 = cv[3];
    uint32_t s4 = cv[4], s5 = cv[5], s6 = cv[6], s7 = cv[7];
    uint32_t s8 = kB3Iv[0], s9 = kB3Iv[1], s10 = kB3Iv[2], s11 = kB3Iv[3];
    uint32_t s12 = (uint32_t)counter;
    uint32_t s13 = (uint32_t)(counter >> 32);
    uint32_t s14 = block_len;
    uint32_t s15 = flags;

    const uint32_t m0 = m[0], m1 = m[1], m2 = m[2], m3 = m[3];
    const uint32_t m4 = m[4], m5 = m[5], m6 = m[6], m7 = m[7];
    const uint32_t m8 = m[8], m9 = m[9], m10 = m[10], m11 = m[11];
    const uint32_t m12 = m[12], m13 = m[13], m14 = m[14], m15 = m[15];

    B3_PASS_SCALAR(m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11, m12, m13,
                   m14, m15);
    B3_PASS_SCALAR(m2, m6, m3, m10, m7, m0, m4, m13, m1, m11, m12, m5, m9, m14,
                   m15, m8);
    B3_PASS_SCALAR(m3, m4, m10, m12, m13, m2, m7, m14, m6, m5, m9, m0, m11, m15,
                   m8, m1);
    B3_PASS_SCALAR(m10, m7, m12, m9, m14, m3, m13, m15, m4, m0, m11, m2, m5, m8,
                   m1, m6);
    B3_PASS_SCALAR(m12, m13, m9, m11, m15, m10, m14, m8, m7, m2, m5, m3, m0, m1,
                   m6, m4);
    B3_PASS_SCALAR(m9, m14, m11, m5, m8, m12, m15, m1, m13, m3, m0, m10, m2, m6,
                   m4, m7);
    B3_PASS_SCALAR(m11, m15, m5, m0, m1, m9, m8, m6, m14, m10, m2, m12, m3, m4,
                   m7, m13);

    out_cv[0] = s0 ^ s8;
    out_cv[1] = s1 ^ s9;
    out_cv[2] = s2 ^ s10;
    out_cv[3] = s3 ^ s11;
    out_cv[4] = s4 ^ s12;
    out_cv[5] = s5 ^ s13;
    out_cv[6] = s6 ^ s14;
    out_cv[7] = s7 ^ s15;
}

static void b3_hash_one_chunk(const uint8_t *chunk, size_t chunk_len,
                              uint64_t chunk_idx, uint32_t root_flag,
                              uint32_t out_cv[8])
{
    uint32_t cv[8];
    memcpy(cv, kB3Iv, sizeof cv);
    if (chunk_len == 0u) {
        uint32_t zero_m[16] = {0};
        b3_compress_scalar(cv, zero_m, chunk_idx, 0u,
                           CODEC_B3_CHUNK_START | CODEC_B3_CHUNK_END |
                               root_flag,
                           out_cv);
        return;
    }
    const size_t n_blocks = (chunk_len + 63u) >> 6;
    for (size_t b = 0u; b < n_blocks; b++) {
        const size_t off = b << 6;
        const size_t blen = (chunk_len - off >= 64u) ? 64u : (chunk_len - off);
        uint32_t m[16];
        if (blen == 64u) {
            memcpy(m, chunk + off, 64u);
        } else {
            memset(m, 0, sizeof m);
            memcpy(m, chunk + off, blen);
        }
        uint32_t fl = 0u;
        if (b == 0u) {
            fl |= CODEC_B3_CHUNK_START;
        }
        if (b + 1u == n_blocks) {
            fl |= CODEC_B3_CHUNK_END | root_flag;
        }
        b3_compress_scalar(cv, m, chunk_idx, (uint32_t)blen, fl, cv);
    }
    memcpy(out_cv, cv, sizeof cv);
}

static inline uint32x4_t b3_rot16_neon(uint32x4_t x)
{
    return vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(x)));
}

static inline uint32x4_t b3_rot12_neon(uint32x4_t x)
{
    return vsriq_n_u32(vshlq_n_u32(x, 20), x, 12);
}

static inline uint32x4_t b3_rot8_neon(uint32x4_t x, uint8x16_t mask8)
{
    return vreinterpretq_u32_u8(
        vqtbl1q_u8(vreinterpretq_u8_u32(x), mask8));
}

static inline uint32x4_t b3_rot7_neon(uint32x4_t x)
{
    return vsriq_n_u32(vshlq_n_u32(x, 25), x, 7);
}

static inline void b3_transpose4x4(uint32x4_t r0, uint32x4_t r1, uint32x4_t r2,
                                   uint32x4_t r3, uint32x4_t *c0,
                                   uint32x4_t *c1, uint32x4_t *c2,
                                   uint32x4_t *c3)
{
    uint32x4_t t0 = vzip1q_u32(r0, r1);
    uint32x4_t t1 = vzip2q_u32(r0, r1);
    uint32x4_t t2 = vzip1q_u32(r2, r3);
    uint32x4_t t3 = vzip2q_u32(r2, r3);
    *c0 = vreinterpretq_u32_u64(
        vtrn1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
    *c1 = vreinterpretq_u32_u64(
        vtrn2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
    *c2 = vreinterpretq_u32_u64(
        vtrn1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
    *c3 = vreinterpretq_u32_u64(
        vtrn2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
}

#define B3_STEP_NEON(a, b, c, d, mx, my)                                       \
    do {                                                                       \
        a = vaddq_u32(vaddq_u32(a, b), (mx));                                  \
        d = b3_rot16_neon(veorq_u32(d, a));                                    \
        c = vaddq_u32(c, d);                                                   \
        b = b3_rot12_neon(veorq_u32(b, c));                                    \
        a = vaddq_u32(vaddq_u32(a, b), (my));                                  \
        d = b3_rot8_neon(veorq_u32(d, a), mask8);                              \
        c = vaddq_u32(c, d);                                                   \
        b = b3_rot7_neon(veorq_u32(b, c));                                     \
    } while (0)

#define B3_PASS_NEON(x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12,    \
                     x13, x14, x15)                                            \
    do {                                                                       \
        B3_STEP_NEON(v0, v4, v8, v12, x0, x1);                                 \
        B3_STEP_NEON(v1, v5, v9, v13, x2, x3);                                 \
        B3_STEP_NEON(v2, v6, v10, v14, x4, x5);                                \
        B3_STEP_NEON(v3, v7, v11, v15, x6, x7);                                \
        B3_STEP_NEON(v0, v5, v10, v15, x8, x9);                                \
        B3_STEP_NEON(v1, v6, v11, v12, x10, x11);                              \
        B3_STEP_NEON(v2, v7, v8, v13, x12, x13);                               \
        B3_STEP_NEON(v3, v4, v9, v14, x14, x15);                               \
    } while (0)

// Hashes 4 full 1024-byte chunks starting at base_idx in 4-way NEON SIMD with
// named registers (zero dynamic schedule indexing) and stores 4 x 8-word
// chaining values contiguously in out_cvs[32].
static void b3_hash4_chunks_neon(const uint8_t *p0, const uint8_t *p1,
                                 const uint8_t *p2, const uint8_t *p3,
                                 uint64_t base_idx, uint32_t out_cvs[32])
{
    static const uint8_t kRot8Idx[16] = {
        1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12,
    };
    const uint8x16_t mask8 = vld1q_u8(kRot8Idx);

    uint32x4_t cv0 = vdupq_n_u32(kB3Iv[0]);
    uint32x4_t cv1 = vdupq_n_u32(kB3Iv[1]);
    uint32x4_t cv2 = vdupq_n_u32(kB3Iv[2]);
    uint32x4_t cv3 = vdupq_n_u32(kB3Iv[3]);
    uint32x4_t cv4 = vdupq_n_u32(kB3Iv[4]);
    uint32x4_t cv5 = vdupq_n_u32(kB3Iv[5]);
    uint32x4_t cv6 = vdupq_n_u32(kB3Iv[6]);
    uint32x4_t cv7 = vdupq_n_u32(kB3Iv[7]);

    const uint32_t lo_arr[4] = {
        (uint32_t)(base_idx + 0ull),
        (uint32_t)(base_idx + 1ull),
        (uint32_t)(base_idx + 2ull),
        (uint32_t)(base_idx + 3ull),
    };
    const uint32_t hi_arr[4] = {
        (uint32_t)((base_idx + 0ull) >> 32),
        (uint32_t)((base_idx + 1ull) >> 32),
        (uint32_t)((base_idx + 2ull) >> 32),
        (uint32_t)((base_idx + 3ull) >> 32),
    };
    const uint32x4_t ctr_lo = vld1q_u32(lo_arr);
    const uint32x4_t ctr_hi = vld1q_u32(hi_arr);

    for (uint32_t blk = 0u; blk < 16u; blk++) {
        const size_t off = (size_t)blk << 6;
        uint32x4_t m0, m1, m2, m3, m4, m5, m6, m7;
        uint32x4_t m8, m9, m10, m11, m12, m13, m14, m15;
        b3_transpose4x4(vreinterpretq_u32_u8(vld1q_u8(p0 + off)),
                        vreinterpretq_u32_u8(vld1q_u8(p1 + off)),
                        vreinterpretq_u32_u8(vld1q_u8(p2 + off)),
                        vreinterpretq_u32_u8(vld1q_u8(p3 + off)), &m0, &m1, &m2,
                        &m3);
        b3_transpose4x4(vreinterpretq_u32_u8(vld1q_u8(p0 + off + 16u)),
                        vreinterpretq_u32_u8(vld1q_u8(p1 + off + 16u)),
                        vreinterpretq_u32_u8(vld1q_u8(p2 + off + 16u)),
                        vreinterpretq_u32_u8(vld1q_u8(p3 + off + 16u)), &m4,
                        &m5, &m6, &m7);
        b3_transpose4x4(vreinterpretq_u32_u8(vld1q_u8(p0 + off + 32u)),
                        vreinterpretq_u32_u8(vld1q_u8(p1 + off + 32u)),
                        vreinterpretq_u32_u8(vld1q_u8(p2 + off + 32u)),
                        vreinterpretq_u32_u8(vld1q_u8(p3 + off + 32u)), &m8,
                        &m9, &m10, &m11);
        b3_transpose4x4(vreinterpretq_u32_u8(vld1q_u8(p0 + off + 48u)),
                        vreinterpretq_u32_u8(vld1q_u8(p1 + off + 48u)),
                        vreinterpretq_u32_u8(vld1q_u8(p2 + off + 48u)),
                        vreinterpretq_u32_u8(vld1q_u8(p3 + off + 48u)), &m12,
                        &m13, &m14, &m15);

        uint32_t fl = 0u;
        if (blk == 0u) {
            fl |= CODEC_B3_CHUNK_START;
        }
        if (blk == 15u) {
            fl |= CODEC_B3_CHUNK_END;
        }

        uint32x4_t v0 = cv0, v1 = cv1, v2 = cv2, v3 = cv3;
        uint32x4_t v4 = cv4, v5 = cv5, v6 = cv6, v7 = cv7;
        uint32x4_t v8 = vdupq_n_u32(kB3Iv[0]);
        uint32x4_t v9 = vdupq_n_u32(kB3Iv[1]);
        uint32x4_t v10 = vdupq_n_u32(kB3Iv[2]);
        uint32x4_t v11 = vdupq_n_u32(kB3Iv[3]);
        uint32x4_t v12 = ctr_lo;
        uint32x4_t v13 = ctr_hi;
        uint32x4_t v14 = vdupq_n_u32(64u);
        uint32x4_t v15 = vdupq_n_u32(fl);

        B3_PASS_NEON(m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11, m12, m13,
                     m14, m15);
        B3_PASS_NEON(m2, m6, m3, m10, m7, m0, m4, m13, m1, m11, m12, m5, m9,
                     m14, m15, m8);
        B3_PASS_NEON(m3, m4, m10, m12, m13, m2, m7, m14, m6, m5, m9, m0, m11,
                     m15, m8, m1);
        B3_PASS_NEON(m10, m7, m12, m9, m14, m3, m13, m15, m4, m0, m11, m2, m5,
                     m8, m1, m6);
        B3_PASS_NEON(m12, m13, m9, m11, m15, m10, m14, m8, m7, m2, m5, m3, m0,
                     m1, m6, m4);
        B3_PASS_NEON(m9, m14, m11, m5, m8, m12, m15, m1, m13, m3, m0, m10, m2,
                     m6, m4, m7);
        B3_PASS_NEON(m11, m15, m5, m0, m1, m9, m8, m6, m14, m10, m2, m12, m3,
                     m4, m7, m13);

        cv0 = veorq_u32(v0, v8);
        cv1 = veorq_u32(v1, v9);
        cv2 = veorq_u32(v2, v10);
        cv3 = veorq_u32(v3, v11);
        cv4 = veorq_u32(v4, v12);
        cv5 = veorq_u32(v5, v13);
        cv6 = veorq_u32(v6, v14);
        cv7 = veorq_u32(v7, v15);
    }

    // Transpose 8 words x 4 chunks back to AoS 4 x uint32_t[8].
    uint32x4_t a0, a1, a2, a3, b0, b1, b2, b3;
    b3_transpose4x4(cv0, cv1, cv2, cv3, &a0, &a1, &a2, &a3);
    b3_transpose4x4(cv4, cv5, cv6, cv7, &b0, &b1, &b2, &b3);
    vst1q_u32(out_cvs + 0, a0);
    vst1q_u32(out_cvs + 4, b0);
    vst1q_u32(out_cvs + 8, a1);
    vst1q_u32(out_cvs + 12, b1);
    vst1q_u32(out_cvs + 16, a2);
    vst1q_u32(out_cvs + 20, b2);
    vst1q_u32(out_cvs + 24, a3);
    vst1q_u32(out_cvs + 28, b3);
}

static void b3_parent_cv(const uint32_t left[8], const uint32_t right[8],
                         uint32_t flags, uint32_t out[8])
{
    uint32_t m[16];
    memcpy(m, left, 32u);
    memcpy(m + 8, right, 32u);
    b3_compress_scalar(kB3Iv, m, 0ull, 64u, CODEC_B3_PARENT | flags, out);
}

// Reduces n_cvs >= 1 chaining values in-place using the exact BLAKE3
// left-balanced binary Merkle tree. When emit_root != 0 and n_cvs >= 2, the
// final parent compression sets CODEC_B3_ROOT.
static void b3_reduce_cvs_inplace(uint32_t *cvs, uint64_t n_cvs, int emit_root)
{
    while (n_cvs > 1ull) {
        const uint32_t root_fl =
            (emit_root && n_cvs == 2ull) ? CODEC_B3_ROOT : 0u;
        uint64_t out_n = 0ull;
        uint64_t i = 0ull;
        while (i + 1ull < n_cvs) {
            b3_parent_cv(cvs + i * 8ull, cvs + (i + 1ull) * 8ull, root_fl,
                         cvs + out_n * 8ull);
            out_n++;
            i += 2ull;
        }
        if (i < n_cvs) {
            if (out_n != i) {
                memcpy(cvs + out_n * 8ull, cvs + i * 8ull, 32u);
            }
            out_n++;
        }
        n_cvs = out_n;
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_codec_blake3_reduce_cvs(uint32_t *cvs, uint64_t n_cvs,
                               uint8_t digest_out[BM_CODEC_BLAKE3_OUT_BYTES])
{
    b3_reduce_cvs_inplace(cvs, n_cvs, 1);
    for (int i = 0; i < 8; i++) {
        codec_store32(digest_out + i * 4, cvs[i]);
    }
}

// Hashes a super-chunk of k <= 64 consecutive chunks starting at c0 into one
// 8-word chaining value (exact BLAKE3 left-balanced subtree of those k chunks).
static void b3_hash_super_group(const uint8_t *data, size_t total_bytes,
                                uint64_t c0, uint64_t k, uint32_t out_cv[8])
{
    uint32_t local_cvs[64 * 8];
    uint64_t i = 0ull;
    while (i + 4ull <= k) {
        const uint64_t ci = c0 + i;
        const size_t o0 = (size_t)ci << 10;
        const size_t o3 = (size_t)(ci + 3ull) << 10;
        if (o3 + 1024u <= total_bytes) {
            b3_hash4_chunks_neon(data + o0, data + o0 + 1024u,
                                 data + o0 + 2048u, data + o0 + 3072u, ci,
                                 local_cvs + i * 8ull);
            i += 4ull;
            continue;
        }
        break;
    }
    while (i < k) {
        const uint64_t ci = c0 + i;
        const size_t off = (size_t)ci << 10;
        const size_t rem = total_bytes - off;
        const size_t clen = rem > 1024u ? 1024u : rem;
        b3_hash_one_chunk(data + off, clen, ci, 0u, local_cvs + i * 8ull);
        i++;
    }
    b3_reduce_cvs_inplace(local_cvs, k, 0);
    memcpy(out_cv, local_cvs, 32u);
}

typedef struct b3_super_par_ctx {
    const uint8_t *data;
    size_t total_bytes;
    uint64_t start_group; // in multiples of 64-chunk groups
    uint64_t n_groups;
    uint64_t total_chunks;
    uint32_t *out_super_cvs;
    uint32_t parts;
} b3_super_par_ctx;

static void b3_super_par_worker(void *arg, uint32_t idx)
{
    b3_super_par_ctx *ctx = (b3_super_par_ctx *)arg;
    const uint64_t lo =
        (ctx->n_groups * (uint64_t)idx) / (uint64_t)ctx->parts;
    const uint64_t hi =
        (ctx->n_groups * (uint64_t)(idx + 1u)) / (uint64_t)ctx->parts;
    for (uint64_t g = lo; g < hi; g++) {
        const uint64_t c0 = (ctx->start_group + g) * 64ull;
        const uint64_t rem = ctx->total_chunks - c0;
        const uint64_t k = rem > 64ull ? 64ull : rem;
        b3_hash_super_group(ctx->data, ctx->total_bytes, c0, k,
                            ctx->out_super_cvs + g * 8ull);
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_codec_blake3_super_groups(const uint8_t *data, size_t total_bytes,
                                 uint64_t start_group, uint64_t n_groups,
                                 uint32_t *out_super_cvs, uint32_t threads)
{
    if (n_groups == 0ull) {
        return;
    }
    const uint64_t total_chunks = ((uint64_t)total_bytes + 1023ull) >> 10;
    uint32_t nt = codec_resolve_threads(threads);
    if ((uint64_t)nt > n_groups) {
        nt = (uint32_t)n_groups;
    }
    if (nt <= 1u) {
        for (uint64_t g = 0ull; g < n_groups; g++) {
            const uint64_t c0 = (start_group + g) * 64ull;
            const uint64_t rem = total_chunks - c0;
            const uint64_t k = rem > 64ull ? 64ull : rem;
            b3_hash_super_group(data, total_bytes, c0, k,
                                out_super_cvs + g * 8ull);
        }
        return;
    }
    b3_super_par_ctx ctx;
    ctx.data = data;
    ctx.total_bytes = total_bytes;
    ctx.start_group = start_group;
    ctx.n_groups = n_groups;
    ctx.total_chunks = total_chunks;
    ctx.out_super_cvs = out_super_cvs;
    ctx.parts = nt;
    bm_sme_pool_run(b3_super_par_worker, &ctx, nt);
}

bm_status bm_cpu_codec_blake3(const void *data, size_t n_bytes,
                              uint8_t digest_out[BM_CODEC_BLAKE3_OUT_BYTES],
                              const bm_codec_params *params)
{
    bm_status st = bm_codec_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (digest_out == NULL || (n_bytes > 0u && data == NULL)) {
        return BM_ERR_ARG;
    }
    const uint8_t *src = (const uint8_t *)data;
    if (n_bytes <= 1024u) {
        uint32_t cv[8];
        b3_hash_one_chunk(src, n_bytes, 0ull, CODEC_B3_ROOT, cv);
        for (int i = 0; i < 8; i++) {
            codec_store32(digest_out + i * 4, cv[i]);
        }
        return BM_OK;
    }

    const uint64_t n_chunks = ((uint64_t)n_bytes + 1023ull) >> 10;
    const uint32_t req = (params != NULL) ? params->threads : 0u;
    if (n_chunks <= 64ull) {
        uint32_t cvs[64 * 8];
        uint64_t i = 0ull;
        while (i + 4ull <= n_chunks) {
            const size_t o0 = (size_t)i << 10;
            if (o0 + 4096u <= n_bytes) {
                b3_hash4_chunks_neon(src + o0, src + o0 + 1024u,
                                     src + o0 + 2048u, src + o0 + 3072u, i,
                                     cvs + i * 8ull);
                i += 4ull;
                continue;
            }
            break;
        }
        while (i < n_chunks) {
            const size_t off = (size_t)i << 10;
            const size_t clen = (n_bytes - off > 1024u) ? 1024u : (n_bytes - off);
            b3_hash_one_chunk(src + off, clen, i, 0u, cvs + i * 8ull);
            i++;
        }
        bm_cpu_codec_blake3_reduce_cvs(cvs, n_chunks, digest_out);
        return BM_OK;
    }

    const uint64_t n_groups = (n_chunks + 63ull) >> 6;
    const size_t sc_bytes = (size_t)n_groups * 32u;
    size_t got = 0u;
    uint32_t *super_cvs = (uint32_t *)codec_scratch_acquire(sc_bytes, &got);
    if (super_cvs == NULL) {
        return BM_ERR_MEMORY;
    }
    bm_cpu_codec_blake3_super_groups(src, n_bytes, 0ull, n_groups, super_cvs,
                                     req);
    bm_cpu_codec_blake3_reduce_cvs(super_cvs, n_groups, digest_out);
    codec_scratch_release(super_cvs, got);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 3. Standard-Interop Parallel Chunked LZ4-Raw Compression & Decompression
// ---------------------------------------------------------------------------

static inline uint32_t lz4_hash4(uint32_t v)
{
    return (v * 2654435761u) >> (32u - CODEC_LZ4_HASH_LOG);
}

static inline uint8_t *lz4_write_len(uint8_t *op, size_t len)
{
    while (len >= 255u) {
        *op++ = 255u;
        len -= 255u;
    }
    *op++ = (uint8_t)len;
    return op;
}

static inline void lz4_wildcopy16(uint8_t *d, const uint8_t *s,
                                  const uint8_t *dend)
{
    do {
        vst1q_u8(d, vld1q_u8(s));
        d += 16u;
        s += 16u;
    } while (d < dend);
}

static inline void lz4_wildcopy32(uint8_t *d, const uint8_t *s,
                                  const uint8_t *dend)
{
    do {
        const uint8x16_t a = vld1q_u8(s);
        const uint8x16_t b = vld1q_u8(s + 16u);
        vst1q_u8(d, a);
        vst1q_u8(d + 16u, b);
        d += 32u;
        s += 32u;
    } while (d < dend);
}

static inline void lz4_wildcopy64(uint8_t *d, const uint8_t *s,
                                  const uint8_t *dend)
{
    const uint8x16_t a0 = vld1q_u8(s);
    const uint8x16_t b0 = vld1q_u8(s + 16u);
    vst1q_u8(d, a0);
    vst1q_u8(d + 16u, b0);
    d += 32u;
    s += 32u;
    while (d < dend) {
        const uint8x16_t a = vld1q_u8(s);
        const uint8x16_t b = vld1q_u8(s + 16u);
        const uint8x16_t c = vld1q_u8(s + 32u);
        const uint8x16_t e = vld1q_u8(s + 48u);
        vst1q_u8(d, a);
        vst1q_u8(d + 16u, b);
        vst1q_u8(d + 32u, c);
        vst1q_u8(d + 48u, e);
        d += 64u;
        s += 64u;
    }
}

// Fast 16-bit hash-table LZ4 raw block encoder for chunks <= 64 KiB.
static uint32_t lz4_compress_block_cpu_u16(const uint8_t *src, uint32_t src_len,
                                           uint8_t *dst)
{
    uint8_t *op = dst;
    const size_t bound = (size_t)src_len + (size_t)(src_len / 255u) + 16u;
    uint8_t *const oend = dst + bound;
    const uint8_t *ip = src;
    const uint8_t *anchor = src;
    const uint8_t *const iend = src + src_len;
    const uint8_t *const mflimit = iend - CODEC_LZ4_MFLIMIT;
    const uint8_t *const matchlimit = iend - CODEC_LZ4_LASTLITERALS;

    uint16_t htab[CODEC_LZ4_HASH_SIZE];
    memset(htab, 0, sizeof htab);

    htab[lz4_hash4(codec_load32(ip))] = 0u;
    ip++;
    uint32_t next_val = codec_load32(ip);
    uint32_t forward_h = lz4_hash4(next_val);

    for (;;) {
        const uint8_t *ref = NULL;
        uint32_t step = 1u;
        uint32_t search_miss = (1u << 5);

        const uint8_t *next_ip = ip;
        for (;;) {
            ip = next_ip;
            const uint32_t cur_val = next_val;
            next_ip = ip + step;
            step = search_miss++ >> 5;
            if (__builtin_expect(next_ip > mflimit, 0)) {
                goto emit_last_literals;
            }
            const uint32_t h = forward_h;
            next_val = codec_load32(next_ip);
            forward_h = lz4_hash4(next_val);
            const uint32_t ref_idx = (uint32_t)htab[h];
            htab[h] = (uint16_t)(ip - src);
            ref = src + ref_idx;
            if (ref < ip && codec_load32(ref) == cur_val) {
                break;
            }
        }

        while (ip > anchor && ref > src && ip[-1] == ref[-1]) {
            ip--;
            ref--;
        }

        const size_t lit_len = (size_t)(ip - anchor);
        uint8_t *token = op++;
        if (lit_len >= 15u) {
            *token = (uint8_t)(15u << 4);
            op = lz4_write_len(op, lit_len - 15u);
        } else {
            *token = (uint8_t)(lit_len << 4);
        }
        if (lit_len > 0u) {
            if (lit_len <= 16u && (size_t)(iend - anchor) >= 16u &&
                op < oend && (size_t)(oend - op) >= 16u) {
                vst1q_u8(op, vld1q_u8(anchor));
            } else if (lit_len < 64u && op < oend &&
                       (size_t)(oend - op) >= lit_len + 16u &&
                       (size_t)(iend - anchor) >= lit_len + 16u) {
                lz4_wildcopy16(op, anchor, op + lit_len);
            } else {
                memcpy(op, anchor, lit_len);
            }
            op += lit_len;
        }

        for (;;) {
            const uint16_t off16 = (uint16_t)(ip - ref);
            codec_store16(op, off16);
            op += 2u;

            ip += CODEC_LZ4_MIN_MATCH;
            ref += CODEC_LZ4_MIN_MATCH;
            const uint8_t *const match_start = ip;
            while (ip + 8u <= matchlimit) {
                const uint64_t diff = codec_load64(ip) ^ codec_load64(ref);
                if (diff != 0ull) {
                    ip += (unsigned)__builtin_ctzll(diff) >> 3;
                    goto match_done_u16;
                }
                ip += 8u;
                ref += 8u;
            }
            while (ip < matchlimit && *ip == *ref) {
                ip++;
                ref++;
            }

        match_done_u16:;
            const size_t match_len = (size_t)(ip - match_start);
            if (match_len >= 15u) {
                *token = (uint8_t)(*token | 15u);
                op = lz4_write_len(op, match_len - 15u);
            } else {
                *token = (uint8_t)(*token | (uint8_t)match_len);
            }

            anchor = ip;
            if (__builtin_expect(ip > mflimit, 0)) {
                goto emit_last_literals;
            }

            htab[lz4_hash4(codec_load32(ip - 2))] =
                (uint16_t)((ip - 2) - src);

            const uint32_t cur_v = codec_load32(ip);
            const uint32_t h = lz4_hash4(cur_v);
            const uint32_t ref_idx = (uint32_t)htab[h];
            htab[h] = (uint16_t)(ip - src);
            ref = src + ref_idx;
            if (ref >= ip || codec_load32(ref) != cur_v) {
                break;
            }
            token = op++;
            *token = 0u;
        }

        ip++;
        if (__builtin_expect(ip > mflimit, 0)) {
            break;
        }
        next_val = codec_load32(ip);
        forward_h = lz4_hash4(next_val);
    }

emit_last_literals:;
    const size_t last_lit = (size_t)(iend - anchor);
    if (last_lit >= 15u) {
        *op++ = (uint8_t)(15u << 4);
        op = lz4_write_len(op, last_lit - 15u);
    } else {
        *op++ = (uint8_t)(last_lit << 4);
    }
    if (last_lit > 0u) {
        memcpy(op, anchor, last_lit);
        op += last_lit;
    }
    return (uint32_t)(op - dst);
}

// Compresses one raw block into a 100% standard LZ4 raw block.
// Caller guarantees dst_cap >= bm_codec_lz4_chunk_bound(src_len).
static uint32_t lz4_compress_block_cpu(const uint8_t *src, uint32_t src_len,
                                       uint8_t *dst)
{
    if (src_len == 0u) {
        return 0u;
    }
    if (src_len < CODEC_LZ4_MFLIMIT + 1u) {
        uint8_t *op = dst;
        if (src_len >= 15u) {
            *op++ = (uint8_t)(15u << 4);
            op = lz4_write_len(op, src_len - 15u);
        } else {
            *op++ = (uint8_t)(src_len << 4);
        }
        memcpy(op, src, src_len);
        op += src_len;
        return (uint32_t)(op - dst);
    }
    if (src_len <= 65536u) {
        return lz4_compress_block_cpu_u16(src, src_len, dst);
    }

    uint8_t *op = dst;
    const uint8_t *ip = src;
    const uint8_t *anchor = src;
    const uint8_t *const iend = src + src_len;
    const uint8_t *const mflimit = iend - CODEC_LZ4_MFLIMIT;
    const uint8_t *const matchlimit = iend - CODEC_LZ4_LASTLITERALS;

    uint32_t htab[CODEC_LZ4_HASH_SIZE];
    memset(htab, 0, sizeof htab);

    // Seed hash table at position 0 and begin scanning at position 1.
    htab[lz4_hash4(codec_load32(ip))] = 0u;
    ip++;

    uint32_t forward_h = lz4_hash4(codec_load32(ip));

    for (;;) {
        const uint8_t *ref = NULL;
        uint32_t step = 1u;
        uint32_t search_miss = (1u << 6);

        // Find next match with incompressible step acceleration.
        const uint8_t *next_ip = ip;
        for (;;) {
            ip = next_ip;
            next_ip = ip + step;
            step = search_miss++ >> 6;
            if (next_ip > mflimit) {
                goto emit_last_literals;
            }
            const uint32_t h = forward_h;
            forward_h = lz4_hash4(codec_load32(next_ip));
            const uint32_t ref_idx = htab[h];
            htab[h] = (uint32_t)(ip - src);
            ref = src + ref_idx;
            const size_t dist = (size_t)(ip - ref);
            if (dist > 0u && dist <= CODEC_LZ4_MAX_DIST &&
                codec_load32(ref) == codec_load32(ip)) {
                break;
            }
        }

        // Extend match backwards while anchor < ip and ref > src.
        while (ip > anchor && ref > src && ip[-1] == ref[-1]) {
            ip--;
            ref--;
        }

        // Emit literals [anchor, ip) and loop over adjacent follow-up matches.
        const size_t lit_len = (size_t)(ip - anchor);
        uint8_t *token = op++;
        if (lit_len >= 15u) {
            *token = (uint8_t)(15u << 4);
            op = lz4_write_len(op, lit_len - 15u);
        } else {
            *token = (uint8_t)(lit_len << 4);
        }
        if (lit_len > 0u) {
            if (lit_len <= 16u) {
                memcpy(op, anchor, lit_len);
            } else {
                const uint8_t *s = anchor;
                uint8_t *d = op;
                size_t rem = lit_len;
                while (rem >= 16u) {
                    vst1q_u8(d, vld1q_u8(s));
                    s += 16u;
                    d += 16u;
                    rem -= 16u;
                }
                if (rem > 0u) {
                    memcpy(d, s, rem);
                }
            }
            op += lit_len;
        }

        for (;;) {
            const uint16_t off16 = (uint16_t)(ip - ref);
            codec_store16(op, off16);
            op += 2u;

            ip += CODEC_LZ4_MIN_MATCH;
            ref += CODEC_LZ4_MIN_MATCH;
            const uint8_t *const match_start = ip;
            while (ip + 8u <= matchlimit) {
                const uint64_t diff = codec_load64(ip) ^ codec_load64(ref);
                if (diff != 0ull) {
                    ip += (unsigned)__builtin_ctzll(diff) >> 3;
                    goto match_done;
                }
                ip += 8u;
                ref += 8u;
            }
            while (ip < matchlimit && *ip == *ref) {
                ip++;
                ref++;
            }

        match_done:;
            const size_t match_len = (size_t)(ip - match_start);
            if (match_len >= 15u) {
                *token = (uint8_t)(*token | 15u);
                op = lz4_write_len(op, match_len - 15u);
            } else {
                *token = (uint8_t)(*token | (uint8_t)match_len);
            }

            anchor = ip;
            if (ip > mflimit) {
                goto emit_last_literals;
            }

            htab[lz4_hash4(codec_load32(ip - 2))] =
                (uint32_t)((ip - 2) - src);

            const uint32_t h = lz4_hash4(codec_load32(ip));
            const uint32_t ref_idx = htab[h];
            htab[h] = (uint32_t)(ip - src);
            ref = src + ref_idx;
            const size_t dist = (size_t)(ip - ref);
            if (dist == 0u || dist > CODEC_LZ4_MAX_DIST ||
                codec_load32(ref) != codec_load32(ip)) {
                break;
            }
            token = op++;
            *token = 0u;
        }

        ip++;
        if (ip > mflimit) {
            break;
        }
        forward_h = lz4_hash4(codec_load32(ip));
    }

emit_last_literals:;
    const size_t last_lit = (size_t)(iend - anchor);
    if (last_lit >= 15u) {
        *op++ = (uint8_t)(15u << 4);
        op = lz4_write_len(op, last_lit - 15u);
    } else {
        *op++ = (uint8_t)(last_lit << 4);
    }
    if (last_lit > 0u) {
        memcpy(op, anchor, last_lit);
        op += last_lit;
    }
    return (uint32_t)(op - dst);
}

// Strictly bounds-checked standard LZ4 raw block decoder (ASan/UBSan safe on
// arbitrary hostile/corrupt byte streams). Unified NEON wild-copy interior loop
// with 1-instruction vqtbl1q_u8 pattern expansion for all offsets 1..15,
// followed by a strict byte-exact tail loop.
static bm_status lz4_decompress_block_cpu(const uint8_t *src, size_t src_len,
                                          uint8_t *dst, size_t dst_len)
{
    static const uint8_t kPatIdx[16][16] = {
        {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
        {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1},
        {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0},
        {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3},
        {0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0},
        {0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3},
        {0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1},
        {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7},
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6},
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5},
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 1, 2, 3, 4},
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3},
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2},
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 0, 1},
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0},
    };
    static const size_t kPatStep[16] = {
        0u, 16u, 16u, 15u, 16u, 15u, 12u, 14u,
        16u, 9u, 10u, 11u, 12u, 13u, 14u, 15u,
    };

    if (dst_len == 0u) {
        return (src_len == 0u) ? BM_OK : BM_ERR_ARG;
    }
    if (src_len == 0u) {
        return BM_ERR_ARG;
    }

    const uint8_t *ip = src;
    const uint8_t *const iend = src + src_len;
    uint8_t *op = dst;
    uint8_t *const oend = dst + dst_len;
    uint8_t tail_token = 0u;

    if (src_len >= 64u && dst_len >= 64u) {
        const uint8_t *const ilim = iend - 64u;
        uint8_t *const olim = oend - 64u;
        while (ip <= ilim && op <= olim) {
            const uint8_t token = *ip++;
            size_t lit_len = (size_t)(token >> 4);
            const uint32_t ml_code = (uint32_t)(token & 0x0Fu);

            if (__builtin_expect(lit_len < 15u, 1)) {
                vst1q_u8(op, vld1q_u8(ip));
                ip += lit_len;
                op += lit_len;
            } else {
                const size_t rem_out = (size_t)(oend - op);
                uint8_t b = *ip++;
                if (__builtin_expect((size_t)b > rem_out - lit_len, 0)) {
                    return BM_ERR_ARG;
                }
                lit_len += (size_t)b;
                if (__builtin_expect(b == 255u, 0)) {
                    do {
                        if (__builtin_expect(ip >= iend, 0)) {
                            return BM_ERR_ARG;
                        }
                        b = *ip++;
                        if (__builtin_expect((size_t)b > rem_out - lit_len, 0)) {
                            return BM_ERR_ARG;
                        }
                        lit_len += (size_t)b;
                    } while (b == 255u);
                }
                if (__builtin_expect(lit_len > (size_t)(iend - ip), 0)) {
                    return BM_ERR_ARG;
                }
                if (__builtin_expect(ip + lit_len <= ilim &&
                                         op + lit_len <= olim,
                                     1)) {
                    lz4_wildcopy64(op, ip, op + lit_len);
                    ip += lit_len;
                    op += lit_len;
                } else {
                    memcpy(op, ip, lit_len);
                    ip += lit_len;
                    op += lit_len;
                    if (ip == iend) {
                        return (op == oend) ? BM_OK : BM_ERR_ARG;
                    }
                    tail_token = token;
                    goto tail_match;
                }
            }

            const uint32_t offset = (uint32_t)codec_load16(ip);
            ip += 2u;
            if (__builtin_expect((size_t)offset - 1u >= (size_t)(op - dst),
                                 0)) {
                return BM_ERR_ARG;
            }
            const uint8_t *match = op - offset;
            size_t match_len = (size_t)ml_code + CODEC_LZ4_MIN_MATCH;

            if (__builtin_expect(ml_code < 15u, 1)) {
                if (__builtin_expect(offset >= 16u, 1)) {
                    vst1q_u8(op, vld1q_u8(match));
                    if (__builtin_expect(ml_code >= 13u, 0)) {
                        vst1q_u8(op + 16u, vld1q_u8(match + 16u));
                    }
                } else {
                    const uint8x16_t pat =
                        vqtbl1q_u8(vld1q_u8(match), vld1q_u8(kPatIdx[offset]));
                    const size_t step = kPatStep[offset];
                    vst1q_u8(op, pat);
                    if (match_len > step) {
                        vst1q_u8(op + step, pat);
                    }
                }
                op += match_len;
            } else {
                const size_t rem_out = (size_t)(oend - op);
                uint8_t b = *ip++;
                if (__builtin_expect((size_t)b > rem_out - match_len, 0)) {
                    return BM_ERR_ARG;
                }
                match_len += (size_t)b;
                if (__builtin_expect(b == 255u, 0)) {
                    do {
                        if (__builtin_expect(ip >= iend, 0)) {
                            return BM_ERR_ARG;
                        }
                        b = *ip++;
                        if (__builtin_expect((size_t)b > rem_out - match_len,
                                             0)) {
                            return BM_ERR_ARG;
                        }
                        match_len += (size_t)b;
                    } while (b == 255u);
                }
                if (__builtin_expect(offset >= 64u && op + match_len <= olim,
                                     1)) {
                    lz4_wildcopy64(op, match, op + match_len);
                    op += match_len;
                } else if (offset >= 32u && op + match_len <= olim) {
                    lz4_wildcopy32(op, match, op + match_len);
                    op += match_len;
                } else if (offset >= 16u && op + match_len <= olim) {
                    lz4_wildcopy16(op, match, op + match_len);
                    op += match_len;
                } else if (offset < 16u && (size_t)(oend - match) >= 16u &&
                           (size_t)(oend - op) >= 16u) {
                    const uint8x16_t pat =
                        vqtbl1q_u8(vld1q_u8(match), vld1q_u8(kPatIdx[offset]));
                    const size_t step = kPatStep[offset];
                    uint8_t *const mend = op + match_len;
                    uint8_t *p = op;
                    while (p < mend && (size_t)(oend - p) >= 16u) {
                        vst1q_u8(p, pat);
                        p += step;
                    }
                    while (p < mend) {
                        *p = *(p - offset);
                        p++;
                    }
                    op = mend;
                } else {
                    for (size_t k = 0u; k < match_len; k++) {
                        op[k] = match[k];
                    }
                    op += match_len;
                }
            }
        }
    }

    // Strict byte-exact tail loop for the final < 32 input / < 64 output bytes.
    for (;;) {
        if (ip >= iend) {
            return BM_ERR_ARG;
        }
        tail_token = *ip++;
        const size_t lit_out_rem = (size_t)(oend - op);
        size_t lit_len = (size_t)(tail_token >> 4);
        if (lit_len > lit_out_rem) {
            return BM_ERR_ARG;
        }
        if (lit_len == 15u) {
            uint8_t b;
            do {
                if (ip >= iend) {
                    return BM_ERR_ARG;
                }
                b = *ip++;
                if ((size_t)b > lit_out_rem - lit_len) {
                    return BM_ERR_ARG;
                }
                lit_len += (size_t)b;
            } while (b == 255u);
        }

        if (lit_len > (size_t)(iend - ip)) {
            return BM_ERR_ARG;
        }

        if (lit_len > 0u) {
            memcpy(op, ip, lit_len);
            ip += lit_len;
            op += lit_len;
        }

        if (ip == iend) {
            return (op == oend) ? BM_OK : BM_ERR_ARG;
        }

    tail_match:;
        if ((size_t)(iend - ip) < 2u) {
            return BM_ERR_ARG;
        }
        const uint32_t offset = (uint32_t)codec_load16(ip);
        ip += 2u;
        if (offset == 0u || (size_t)offset > (size_t)(op - dst)) {
            return BM_ERR_ARG;
        }

        const size_t match_out_rem = (size_t)(oend - op);
        size_t match_len = (size_t)(tail_token & 0x0Fu) + CODEC_LZ4_MIN_MATCH;
        if (match_len > match_out_rem) {
            return BM_ERR_ARG;
        }
        if ((tail_token & 0x0Fu) == 15u) {
            uint8_t b;
            do {
                if (ip >= iend) {
                    return BM_ERR_ARG;
                }
                b = *ip++;
                if ((size_t)b > match_out_rem - match_len) {
                    return BM_ERR_ARG;
                }
                match_len += (size_t)b;
            } while (b == 255u);
        }

        const uint8_t *match = op - offset;
        for (size_t k = 0u; k < match_len; k++) {
            op[k] = match[k];
        }
        op += match_len;
    }
}

typedef struct lz4_enc_par_ctx {
    const bm_codec_lz4_desc *desc;
    const uint8_t *src;
    uint8_t *comp_out;
    uint64_t *offsets;
    uint32_t *comp_bytes;
    uint32_t start_chunk;
    uint32_t end_chunk;
    uint32_t parts;
} lz4_enc_par_ctx;

static void lz4_enc_par_worker(void *arg, uint32_t idx)
{
    lz4_enc_par_ctx *ctx = (lz4_enc_par_ctx *)arg;
    const uint32_t n = ctx->end_chunk - ctx->start_chunk;
    const uint32_t lo = ctx->start_chunk + (uint32_t)(((uint64_t)n * idx) / ctx->parts);
    const uint32_t hi =
        ctx->start_chunk + (uint32_t)(((uint64_t)n * (idx + 1u)) / ctx->parts);
    const uint64_t cs = (uint64_t)ctx->desc->chunk_size;
    const uint64_t stride = (uint64_t)ctx->desc->slot_stride;
    const uint64_t total_raw = ctx->desc->raw_bytes;
    for (uint32_t c = lo; c < hi; c++) {
        const uint64_t raw_off = (uint64_t)c * cs;
        const uint32_t raw_len =
            (total_raw - raw_off > cs) ? (uint32_t)cs : (uint32_t)(total_raw - raw_off);
        const uint64_t out_off = (uint64_t)c * stride;
        const uint32_t written =
            lz4_compress_block_cpu(ctx->src + raw_off, raw_len,
                                   ctx->comp_out + out_off);
        ctx->offsets[c] = out_off;
        ctx->comp_bytes[c] = written;
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_codec_lz4_compress_slice(const bm_codec_lz4_desc *desc,
                                const uint8_t *src, uint8_t *comp_out,
                                uint64_t *chunk_offsets,
                                uint32_t *chunk_comp_bytes,
                                uint32_t start_chunk, uint32_t end_chunk,
                                uint32_t threads)
{
    if (start_chunk >= end_chunk) {
        return;
    }
    const uint32_t n = end_chunk - start_chunk;
    uint32_t nt = codec_resolve_threads(threads);
    if (nt > n) {
        nt = n;
    }
    if (nt <= 1u) {
        const uint64_t cs = (uint64_t)desc->chunk_size;
        const uint64_t stride = (uint64_t)desc->slot_stride;
        for (uint32_t c = start_chunk; c < end_chunk; c++) {
            const uint64_t raw_off = (uint64_t)c * cs;
            const uint32_t raw_len =
                (desc->raw_bytes - raw_off > cs)
                    ? (uint32_t)cs
                    : (uint32_t)(desc->raw_bytes - raw_off);
            const uint64_t out_off = (uint64_t)c * stride;
            chunk_offsets[c] = out_off;
            chunk_comp_bytes[c] =
                lz4_compress_block_cpu(src + raw_off, raw_len,
                                       comp_out + out_off);
        }
        return;
    }
    lz4_enc_par_ctx ctx;
    ctx.desc = desc;
    ctx.src = src;
    ctx.comp_out = comp_out;
    ctx.offsets = chunk_offsets;
    ctx.comp_bytes = chunk_comp_bytes;
    ctx.start_chunk = start_chunk;
    ctx.end_chunk = end_chunk;
    ctx.parts = nt;
    bm_sme_pool_run(lz4_enc_par_worker, &ctx, nt);
}

bm_status bm_cpu_codec_lz4_compress(const bm_codec_lz4_desc *desc,
                                    const void *src, void *comp_out,
                                    size_t comp_cap, uint64_t *chunk_offsets,
                                    uint32_t *chunk_comp_bytes,
                                    uint64_t *total_comp_bytes_out,
                                    const bm_codec_params *params)
{
    bm_status st = bm_codec_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    st = bm_codec_lz4_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (desc->raw_bytes == 0ull) {
        if (total_comp_bytes_out != NULL) {
            *total_comp_bytes_out = 0ull;
        }
        return BM_OK;
    }
    const uint64_t need = bm_codec_lz4_max_comp_bytes(desc);
    if (src == NULL || comp_out == NULL || chunk_offsets == NULL ||
        chunk_comp_bytes == NULL || (uint64_t)comp_cap < need) {
        return BM_ERR_ARG;
    }
    const size_t off_sz = (size_t)desc->n_chunks * sizeof(uint64_t);
    const size_t len_sz = (size_t)desc->n_chunks * sizeof(uint32_t);
    if (codec_ranges_overlap(src, (size_t)desc->raw_bytes, comp_out,
                             (size_t)need) ||
        codec_ranges_overlap(src, (size_t)desc->raw_bytes, chunk_offsets,
                             off_sz) ||
        codec_ranges_overlap(src, (size_t)desc->raw_bytes, chunk_comp_bytes,
                             len_sz) ||
        codec_ranges_overlap(comp_out, (size_t)need, chunk_offsets, off_sz) ||
        codec_ranges_overlap(comp_out, (size_t)need, chunk_comp_bytes,
                             len_sz) ||
        codec_ranges_overlap(chunk_offsets, off_sz, chunk_comp_bytes, len_sz)) {
        return BM_ERR_ARG;
    }

    const uint32_t req = (params != NULL) ? params->threads : 0u;
    bm_cpu_codec_lz4_compress_slice(desc, (const uint8_t *)src,
                                    (uint8_t *)comp_out, chunk_offsets,
                                    chunk_comp_bytes, 0u, desc->n_chunks, req);
    if (total_comp_bytes_out != NULL) {
        uint64_t sum = 0ull;
        for (uint32_t c = 0u; c < desc->n_chunks; c++) {
            sum += (uint64_t)chunk_comp_bytes[c];
        }
        *total_comp_bytes_out = sum;
    }
    return BM_OK;
}

typedef struct lz4_dec_par_ctx {
    const bm_codec_lz4_desc *desc;
    const uint8_t *comp;
    size_t comp_bytes;
    const uint64_t *offsets;
    const uint32_t *comp_lens;
    uint8_t *dst;
    uint32_t start_chunk;
    uint32_t end_chunk;
    uint32_t parts;
    _Atomic uint32_t failed;
} lz4_dec_par_ctx;

static void lz4_dec_par_worker(void *arg, uint32_t idx)
{
    lz4_dec_par_ctx *ctx = (lz4_dec_par_ctx *)arg;
    const uint32_t n = ctx->end_chunk - ctx->start_chunk;
    const uint32_t lo =
        ctx->start_chunk + (uint32_t)(((uint64_t)n * idx) / ctx->parts);
    const uint32_t hi =
        ctx->start_chunk + (uint32_t)(((uint64_t)n * (idx + 1u)) / ctx->parts);
    const uint64_t cs = (uint64_t)ctx->desc->chunk_size;
    const uint64_t total_raw = ctx->desc->raw_bytes;
    for (uint32_t c = lo; c < hi; c++) {
        if (atomic_load_explicit(&ctx->failed, memory_order_relaxed) != 0u) {
            break;
        }
        const uint64_t off = ctx->offsets[c];
        const uint64_t clen = (uint64_t)ctx->comp_lens[c];
        if (off > (uint64_t)ctx->comp_bytes ||
            clen > (uint64_t)ctx->comp_bytes - off) {
            atomic_store_explicit(&ctx->failed, 1u, memory_order_relaxed);
            break;
        }
        const uint64_t raw_off = (uint64_t)c * cs;
        const size_t raw_len =
            (total_raw - raw_off > cs) ? (size_t)cs : (size_t)(total_raw - raw_off);
        if (lz4_decompress_block_cpu(ctx->comp + off, (size_t)clen,
                                     ctx->dst + raw_off, raw_len) != BM_OK) {
            atomic_store_explicit(&ctx->failed, 1u, memory_order_relaxed);
            break;
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_codec_lz4_decompress_slice(const bm_codec_lz4_desc *desc,
                                  const uint8_t *comp, size_t comp_bytes,
                                  const uint64_t *chunk_offsets,
                                  const uint32_t *chunk_comp_bytes,
                                  uint8_t *dst, uint32_t start_chunk,
                                  uint32_t end_chunk, uint32_t threads)
{
    if (start_chunk >= end_chunk) {
        return BM_OK;
    }
    const uint32_t n = end_chunk - start_chunk;
    uint32_t nt = codec_resolve_threads(threads);
    if (nt > n) {
        nt = n;
    }
    if (nt <= 1u) {
        const uint64_t cs = (uint64_t)desc->chunk_size;
        for (uint32_t c = start_chunk; c < end_chunk; c++) {
            const uint64_t off = chunk_offsets[c];
            const uint64_t clen = (uint64_t)chunk_comp_bytes[c];
            if (off > (uint64_t)comp_bytes ||
                clen > (uint64_t)comp_bytes - off) {
                return BM_ERR_ARG;
            }
            const uint64_t raw_off = (uint64_t)c * cs;
            const size_t raw_len =
                (desc->raw_bytes - raw_off > cs)
                    ? (size_t)cs
                    : (size_t)(desc->raw_bytes - raw_off);
            bm_status st = lz4_decompress_block_cpu(comp + off, (size_t)clen,
                                                    dst + raw_off, raw_len);
            if (st != BM_OK) {
                return st;
            }
        }
        return BM_OK;
    }
    lz4_dec_par_ctx ctx;
    ctx.desc = desc;
    ctx.comp = comp;
    ctx.comp_bytes = comp_bytes;
    ctx.offsets = chunk_offsets;
    ctx.comp_lens = chunk_comp_bytes;
    ctx.dst = dst;
    ctx.start_chunk = start_chunk;
    ctx.end_chunk = end_chunk;
    ctx.parts = nt;
    atomic_init(&ctx.failed, 0u);
    bm_sme_pool_run(lz4_dec_par_worker, &ctx, nt);
    return atomic_load_explicit(&ctx.failed, memory_order_relaxed) != 0u
               ? BM_ERR_ARG
               : BM_OK;
}

bm_status bm_cpu_codec_lz4_decompress(const bm_codec_lz4_desc *desc,
                                      const void *comp, size_t comp_bytes,
                                      const uint64_t *chunk_offsets,
                                      const uint32_t *chunk_comp_bytes,
                                      void *dst, size_t dst_cap,
                                      const bm_codec_params *params)
{
    bm_status st = bm_codec_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    st = bm_codec_lz4_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (desc->raw_bytes == 0ull) {
        return BM_OK;
    }
    if (comp == NULL || chunk_offsets == NULL || chunk_comp_bytes == NULL ||
        dst == NULL || (uint64_t)dst_cap < desc->raw_bytes) {
        return BM_ERR_ARG;
    }
    const size_t off_sz = (size_t)desc->n_chunks * sizeof(uint64_t);
    const size_t len_sz = (size_t)desc->n_chunks * sizeof(uint32_t);
    if (codec_ranges_overlap(comp, comp_bytes, dst, (size_t)desc->raw_bytes) ||
        codec_ranges_overlap(chunk_offsets, off_sz, dst,
                             (size_t)desc->raw_bytes) ||
        codec_ranges_overlap(chunk_comp_bytes, len_sz, dst,
                             (size_t)desc->raw_bytes)) {
        return BM_ERR_ARG;
    }
    const uint32_t req = (params != NULL) ? params->threads : 0u;
    return bm_cpu_codec_lz4_decompress_slice(
        desc, (const uint8_t *)comp, comp_bytes, chunk_offsets,
        chunk_comp_bytes, (uint8_t *)dst, 0u, desc->n_chunks, req);
}

// ---------------------------------------------------------------------------
// 4A. Vertical 4-Way 128-Element NEON Bit-Packing (Exact 1..32 Bits)
// ---------------------------------------------------------------------------

static inline void bitpack_enc_block_const(const uint32_t *src, uint32_t *dst,
                                           const uint32_t bw)
{
    if (bw == 32u) {
        for (uint32_t g = 0u; g < 32u; g++) {
            vst1q_u32(dst + g * 4u, vld1q_u32(src + g * 4u));
        }
        return;
    }
    const uint32x4_t mask = vdupq_n_u32((1u << bw) - 1u);
    uint32x4_t acc = vdupq_n_u32(0u);
    uint32_t fill = 0u;
    uint32_t out_w = 0u;
    for (uint32_t g = 0u; g < 32u; g++) {
        const uint32x4_t v = vandq_u32(vld1q_u32(src + g * 4u), mask);
        acc = vorrq_u32(acc, vshlq_u32(v, vdupq_n_s32((int32_t)fill)));
        if (fill + bw >= 32u) {
            vst1q_u32(dst + out_w * 4u, acc);
            out_w++;
            const uint32_t rem = fill + bw - 32u;
            acc = (rem > 0u) ? vshlq_u32(v, vdupq_n_s32(-(int32_t)(32u - fill)))
                             : vdupq_n_u32(0u);
            fill = rem;
        } else {
            fill += bw;
        }
    }
}

static inline void bitpack_dec_block_const(const uint32_t *src, uint32_t *dst,
                                           const uint32_t bw)
{
    if (bw == 32u) {
        for (uint32_t g = 0u; g < 32u; g++) {
            vst1q_u32(dst + g * 4u, vld1q_u32(src + g * 4u));
        }
        return;
    }
    const uint32x4_t mask = vdupq_n_u32((1u << bw) - 1u);
    uint32x4_t cur = vld1q_u32(src);
    uint32_t in_w = 1u;
    uint32_t pos = 0u;
    for (uint32_t g = 0u; g < 32u; g++) {
        uint32x4_t v = vshlq_u32(cur, vdupq_n_s32(-(int32_t)pos));
        if (pos + bw > 32u) {
            const uint32x4_t nxt = vld1q_u32(src + in_w * 4u);
            in_w++;
            v = vorrq_u32(v, vshlq_u32(nxt, vdupq_n_s32((int32_t)(32u - pos))));
            cur = nxt;
            pos = pos + bw - 32u;
        } else if (pos + bw == 32u) {
            if (in_w < bw) {
                cur = vld1q_u32(src + in_w * 4u);
                in_w++;
            }
            pos = 0u;
        } else {
            pos += bw;
        }
        vst1q_u32(dst + g * 4u, vandq_u32(v, mask));
    }
}

#define BITPACK_ENC_CASE(BW)                                                   \
    case (BW):                                                                 \
        for (uint64_t b = start_blk; b < full_end; b++) {                      \
            bitpack_enc_block_const(src + b * 128ull,                          \
                                    dst_u32 + b * (uint64_t)(BW) * 4ull,       \
                                    (BW));                                     \
        }                                                                      \
        break

#define BITPACK_DEC_CASE(BW)                                                   \
    case (BW):                                                                 \
        for (uint64_t b = start_blk; b < full_end; b++) {                      \
            bitpack_dec_block_const(src_u32 + b * (uint64_t)(BW) * 4ull,       \
                                    dst + b * 128ull, (BW));                   \
        }                                                                      \
        break

static void bitpack_enc_one_block(const uint32_t *src128, uint32_t *dst_blk,
                                  uint32_t bw)
{
    switch (bw) {
    case 1u: bitpack_enc_block_const(src128, dst_blk, 1u); break;
    case 2u: bitpack_enc_block_const(src128, dst_blk, 2u); break;
    case 3u: bitpack_enc_block_const(src128, dst_blk, 3u); break;
    case 4u: bitpack_enc_block_const(src128, dst_blk, 4u); break;
    case 5u: bitpack_enc_block_const(src128, dst_blk, 5u); break;
    case 6u: bitpack_enc_block_const(src128, dst_blk, 6u); break;
    case 7u: bitpack_enc_block_const(src128, dst_blk, 7u); break;
    case 8u: bitpack_enc_block_const(src128, dst_blk, 8u); break;
    case 9u: bitpack_enc_block_const(src128, dst_blk, 9u); break;
    case 10u: bitpack_enc_block_const(src128, dst_blk, 10u); break;
    case 11u: bitpack_enc_block_const(src128, dst_blk, 11u); break;
    case 12u: bitpack_enc_block_const(src128, dst_blk, 12u); break;
    case 13u: bitpack_enc_block_const(src128, dst_blk, 13u); break;
    case 14u: bitpack_enc_block_const(src128, dst_blk, 14u); break;
    case 15u: bitpack_enc_block_const(src128, dst_blk, 15u); break;
    case 16u: bitpack_enc_block_const(src128, dst_blk, 16u); break;
    case 17u: bitpack_enc_block_const(src128, dst_blk, 17u); break;
    case 18u: bitpack_enc_block_const(src128, dst_blk, 18u); break;
    case 19u: bitpack_enc_block_const(src128, dst_blk, 19u); break;
    case 20u: bitpack_enc_block_const(src128, dst_blk, 20u); break;
    case 21u: bitpack_enc_block_const(src128, dst_blk, 21u); break;
    case 22u: bitpack_enc_block_const(src128, dst_blk, 22u); break;
    case 23u: bitpack_enc_block_const(src128, dst_blk, 23u); break;
    case 24u: bitpack_enc_block_const(src128, dst_blk, 24u); break;
    case 25u: bitpack_enc_block_const(src128, dst_blk, 25u); break;
    case 26u: bitpack_enc_block_const(src128, dst_blk, 26u); break;
    case 27u: bitpack_enc_block_const(src128, dst_blk, 27u); break;
    case 28u: bitpack_enc_block_const(src128, dst_blk, 28u); break;
    case 29u: bitpack_enc_block_const(src128, dst_blk, 29u); break;
    case 30u: bitpack_enc_block_const(src128, dst_blk, 30u); break;
    case 31u: bitpack_enc_block_const(src128, dst_blk, 31u); break;
    case 32u: bitpack_enc_block_const(src128, dst_blk, 32u); break;
    default: break;
    }
}

static void bitpack_dec_one_block(const uint32_t *src_blk, uint32_t *dst128,
                                  uint32_t bw)
{
    switch (bw) {
    case 1u: bitpack_dec_block_const(src_blk, dst128, 1u); break;
    case 2u: bitpack_dec_block_const(src_blk, dst128, 2u); break;
    case 3u: bitpack_dec_block_const(src_blk, dst128, 3u); break;
    case 4u: bitpack_dec_block_const(src_blk, dst128, 4u); break;
    case 5u: bitpack_dec_block_const(src_blk, dst128, 5u); break;
    case 6u: bitpack_dec_block_const(src_blk, dst128, 6u); break;
    case 7u: bitpack_dec_block_const(src_blk, dst128, 7u); break;
    case 8u: bitpack_dec_block_const(src_blk, dst128, 8u); break;
    case 9u: bitpack_dec_block_const(src_blk, dst128, 9u); break;
    case 10u: bitpack_dec_block_const(src_blk, dst128, 10u); break;
    case 11u: bitpack_dec_block_const(src_blk, dst128, 11u); break;
    case 12u: bitpack_dec_block_const(src_blk, dst128, 12u); break;
    case 13u: bitpack_dec_block_const(src_blk, dst128, 13u); break;
    case 14u: bitpack_dec_block_const(src_blk, dst128, 14u); break;
    case 15u: bitpack_dec_block_const(src_blk, dst128, 15u); break;
    case 16u: bitpack_dec_block_const(src_blk, dst128, 16u); break;
    case 17u: bitpack_dec_block_const(src_blk, dst128, 17u); break;
    case 18u: bitpack_dec_block_const(src_blk, dst128, 18u); break;
    case 19u: bitpack_dec_block_const(src_blk, dst128, 19u); break;
    case 20u: bitpack_dec_block_const(src_blk, dst128, 20u); break;
    case 21u: bitpack_dec_block_const(src_blk, dst128, 21u); break;
    case 22u: bitpack_dec_block_const(src_blk, dst128, 22u); break;
    case 23u: bitpack_dec_block_const(src_blk, dst128, 23u); break;
    case 24u: bitpack_dec_block_const(src_blk, dst128, 24u); break;
    case 25u: bitpack_dec_block_const(src_blk, dst128, 25u); break;
    case 26u: bitpack_dec_block_const(src_blk, dst128, 26u); break;
    case 27u: bitpack_dec_block_const(src_blk, dst128, 27u); break;
    case 28u: bitpack_dec_block_const(src_blk, dst128, 28u); break;
    case 29u: bitpack_dec_block_const(src_blk, dst128, 29u); break;
    case 30u: bitpack_dec_block_const(src_blk, dst128, 30u); break;
    case 31u: bitpack_dec_block_const(src_blk, dst128, 31u); break;
    case 32u: bitpack_dec_block_const(src_blk, dst128, 32u); break;
    default: break;
    }
}

static void bitpack_enc_range(const uint32_t *src, uint64_t n_elems,
                              uint32_t bw, uint8_t *packed_out,
                              uint64_t start_blk, uint64_t end_blk)
{
    if (start_blk >= end_blk) {
        return;
    }
    const uint64_t full_blocks = n_elems >> 7;
    const uint64_t full_end = end_blk < full_blocks ? end_blk : full_blocks;
    const int aligned_out = ((((uintptr_t)packed_out) & 3u) == 0u);

    if (aligned_out && start_blk < full_end) {
        uint32_t *dst_u32 = (uint32_t *)packed_out;
        switch (bw) {
        BITPACK_ENC_CASE(1u);
        BITPACK_ENC_CASE(2u);
        BITPACK_ENC_CASE(3u);
        BITPACK_ENC_CASE(4u);
        BITPACK_ENC_CASE(5u);
        BITPACK_ENC_CASE(6u);
        BITPACK_ENC_CASE(7u);
        BITPACK_ENC_CASE(8u);
        BITPACK_ENC_CASE(9u);
        BITPACK_ENC_CASE(10u);
        BITPACK_ENC_CASE(11u);
        BITPACK_ENC_CASE(12u);
        BITPACK_ENC_CASE(13u);
        BITPACK_ENC_CASE(14u);
        BITPACK_ENC_CASE(15u);
        BITPACK_ENC_CASE(16u);
        BITPACK_ENC_CASE(17u);
        BITPACK_ENC_CASE(18u);
        BITPACK_ENC_CASE(19u);
        BITPACK_ENC_CASE(20u);
        BITPACK_ENC_CASE(21u);
        BITPACK_ENC_CASE(22u);
        BITPACK_ENC_CASE(23u);
        BITPACK_ENC_CASE(24u);
        BITPACK_ENC_CASE(25u);
        BITPACK_ENC_CASE(26u);
        BITPACK_ENC_CASE(27u);
        BITPACK_ENC_CASE(28u);
        BITPACK_ENC_CASE(29u);
        BITPACK_ENC_CASE(30u);
        BITPACK_ENC_CASE(31u);
        BITPACK_ENC_CASE(32u);
        default: break;
        }
    } else {
        for (uint64_t b = start_blk; b < full_end; b++) {
            uint32_t tmp_out[128];
            bitpack_enc_one_block(src + b * 128ull, tmp_out, bw);
            memcpy(packed_out + b * (uint64_t)bw * 16ull, tmp_out,
                   (size_t)bw * 16u);
        }
    }

    // Handle final partial block if included in [start_blk, end_blk).
    if (end_blk > full_blocks && (n_elems & 127ull) != 0ull) {
        const uint64_t b = full_blocks;
        const size_t rem = (size_t)(n_elems - b * 128ull);
        uint32_t tmp_in[128];
        uint32_t tmp_out[128];
        memset(tmp_in, 0, sizeof tmp_in);
        memcpy(tmp_in, src + b * 128ull, rem * sizeof(uint32_t));
        bitpack_enc_one_block(tmp_in, tmp_out, bw);
        memcpy(packed_out + b * (uint64_t)bw * 16ull, tmp_out,
               (size_t)bw * 16u);
    }
}

static void bitpack_dec_range(const uint8_t *packed, uint64_t n_elems,
                              uint32_t bw, uint32_t *dst, uint64_t start_blk,
                              uint64_t end_blk)
{
    if (start_blk >= end_blk) {
        return;
    }
    const uint64_t full_blocks = n_elems >> 7;
    const uint64_t full_end = end_blk < full_blocks ? end_blk : full_blocks;
    const int aligned_in = ((((uintptr_t)packed) & 3u) == 0u);

    if (aligned_in && start_blk < full_end) {
        const uint32_t *src_u32 = (const uint32_t *)packed;
        switch (bw) {
        BITPACK_DEC_CASE(1u);
        BITPACK_DEC_CASE(2u);
        BITPACK_DEC_CASE(3u);
        BITPACK_DEC_CASE(4u);
        BITPACK_DEC_CASE(5u);
        BITPACK_DEC_CASE(6u);
        BITPACK_DEC_CASE(7u);
        BITPACK_DEC_CASE(8u);
        BITPACK_DEC_CASE(9u);
        BITPACK_DEC_CASE(10u);
        BITPACK_DEC_CASE(11u);
        BITPACK_DEC_CASE(12u);
        BITPACK_DEC_CASE(13u);
        BITPACK_DEC_CASE(14u);
        BITPACK_DEC_CASE(15u);
        BITPACK_DEC_CASE(16u);
        BITPACK_DEC_CASE(17u);
        BITPACK_DEC_CASE(18u);
        BITPACK_DEC_CASE(19u);
        BITPACK_DEC_CASE(20u);
        BITPACK_DEC_CASE(21u);
        BITPACK_DEC_CASE(22u);
        BITPACK_DEC_CASE(23u);
        BITPACK_DEC_CASE(24u);
        BITPACK_DEC_CASE(25u);
        BITPACK_DEC_CASE(26u);
        BITPACK_DEC_CASE(27u);
        BITPACK_DEC_CASE(28u);
        BITPACK_DEC_CASE(29u);
        BITPACK_DEC_CASE(30u);
        BITPACK_DEC_CASE(31u);
        BITPACK_DEC_CASE(32u);
        default: break;
        }
    } else {
        for (uint64_t b = start_blk; b < full_end; b++) {
            uint32_t tmp_in[128];
            memcpy(tmp_in, packed + b * (uint64_t)bw * 16ull,
                   (size_t)bw * 16u);
            bitpack_dec_one_block(tmp_in, dst + b * 128ull, bw);
        }
    }

    if (end_blk > full_blocks && (n_elems & 127ull) != 0ull) {
        const uint64_t b = full_blocks;
        const size_t rem = (size_t)(n_elems - b * 128ull);
        uint32_t tmp_in[128];
        uint32_t tmp_out[128];
        memcpy(tmp_in, packed + b * (uint64_t)bw * 16ull, (size_t)bw * 16u);
        bitpack_dec_one_block(tmp_in, tmp_out, bw);
        memcpy(dst + b * 128ull, tmp_out, rem * sizeof(uint32_t));
    }
}

typedef struct bp_par_ctx {
    const void *in;
    void *out;
    uint64_t n_elems;
    uint32_t bw;
    uint64_t start_blk;
    uint64_t n_blks;
    uint32_t parts;
    int is_decode;
} bp_par_ctx;

static void bp_par_worker(void *arg, uint32_t idx)
{
    bp_par_ctx *ctx = (bp_par_ctx *)arg;
    const uint64_t lo = ctx->start_blk +
                        (ctx->n_blks * (uint64_t)idx) / (uint64_t)ctx->parts;
    const uint64_t hi = ctx->start_blk +
                        (ctx->n_blks * (uint64_t)(idx + 1u)) /
                            (uint64_t)ctx->parts;
    if (ctx->is_decode) {
        bitpack_dec_range((const uint8_t *)ctx->in, ctx->n_elems, ctx->bw,
                          (uint32_t *)ctx->out, lo, hi);
    } else {
        bitpack_enc_range((const uint32_t *)ctx->in, ctx->n_elems, ctx->bw,
                          (uint8_t *)ctx->out, lo, hi);
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_codec_bitpack_encode_slice(const uint32_t *src, uint64_t n_elems,
                                  uint32_t bit_width, uint8_t *packed_out,
                                  uint64_t start_blk, uint64_t end_blk,
                                  uint32_t threads)
{
    if (start_blk >= end_blk) {
        return;
    }
    const uint64_t nb = end_blk - start_blk;
    uint32_t nt = codec_resolve_threads(threads);
    if (nt <= 1u || nb < CODEC_BITPACK_PAR_MIN_BLOCKS) {
        bitpack_enc_range(src, n_elems, bit_width, packed_out, start_blk,
                          end_blk);
        return;
    }
    if ((uint64_t)nt > nb) {
        nt = (uint32_t)nb;
    }
    bp_par_ctx ctx = {src, packed_out, n_elems, bit_width,
                      start_blk, nb, nt, 0};
    bm_sme_pool_run(bp_par_worker, &ctx, nt);
}

__attribute__((visibility("hidden"))) void
bm_cpu_codec_bitpack_decode_slice(const uint8_t *packed, uint64_t n_elems,
                                  uint32_t bit_width, uint32_t *dst_out,
                                  uint64_t start_blk, uint64_t end_blk,
                                  uint32_t threads)
{
    if (start_blk >= end_blk) {
        return;
    }
    const uint64_t nb = end_blk - start_blk;
    uint32_t nt = codec_resolve_threads(threads);
    if (nt <= 1u || nb < CODEC_BITPACK_PAR_MIN_BLOCKS) {
        bitpack_dec_range(packed, n_elems, bit_width, dst_out, start_blk,
                          end_blk);
        return;
    }
    if ((uint64_t)nt > nb) {
        nt = (uint32_t)nb;
    }
    bp_par_ctx ctx = {packed, dst_out, n_elems, bit_width,
                      start_blk, nb, nt, 1};
    bm_sme_pool_run(bp_par_worker, &ctx, nt);
}

bm_status bm_cpu_codec_bitpack_encode(const uint32_t *src, uint64_t n_elems,
                                      uint32_t bit_width, void *packed_out,
                                      size_t packed_cap,
                                      const bm_codec_params *params)
{
    bm_status st = bm_codec_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (bit_width == 0u || bit_width > BM_CODEC_BITPACK_MAX_WIDTH) {
        return BM_ERR_ARG;
    }
    if (n_elems == 0ull) {
        return BM_OK;
    }
    const uint64_t need = bm_codec_bitpack_bytes(n_elems, bit_width);
    uint64_t src_bytes = 0ull;
    if (need == 0ull || codec_mul_u64_ovf(n_elems, 4ull, &src_bytes)) {
        return BM_ERR_RANGE;
    }
    if (src == NULL || packed_out == NULL || (uint64_t)packed_cap < need) {
        return BM_ERR_ARG;
    }
    if (codec_ranges_overlap(src, (size_t)src_bytes, packed_out,
                             (size_t)need)) {
        return BM_ERR_ARG;
    }
    const uint64_t nb = (n_elems - 1ull) / 128ull + 1ull;
    const uint32_t req = (params != NULL) ? params->threads : 0u;
    bm_cpu_codec_bitpack_encode_slice(src, n_elems, bit_width,
                                      (uint8_t *)packed_out, 0ull, nb, req);
    return BM_OK;
}

bm_status bm_cpu_codec_bitpack_decode(const void *packed, size_t packed_bytes,
                                      uint64_t n_elems, uint32_t bit_width,
                                      uint32_t *dst_out,
                                      const bm_codec_params *params)
{
    bm_status st = bm_codec_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (bit_width == 0u || bit_width > BM_CODEC_BITPACK_MAX_WIDTH) {
        return BM_ERR_ARG;
    }
    if (n_elems == 0ull) {
        return BM_OK;
    }
    const uint64_t need = bm_codec_bitpack_bytes(n_elems, bit_width);
    uint64_t dst_bytes = 0ull;
    if (need == 0ull || codec_mul_u64_ovf(n_elems, 4ull, &dst_bytes)) {
        return BM_ERR_RANGE;
    }
    if (packed == NULL || dst_out == NULL || (uint64_t)packed_bytes < need) {
        return BM_ERR_ARG;
    }
    if (codec_ranges_overlap(packed, (size_t)need, dst_out,
                             (size_t)dst_bytes)) {
        return BM_ERR_ARG;
    }
    const uint64_t nb = (n_elems - 1ull) / 128ull + 1ull;
    const uint32_t req = (params != NULL) ? params->threads : 0u;
    bm_cpu_codec_bitpack_decode_slice((const uint8_t *)packed, n_elems,
                                      bit_width, dst_out, 0ull, nb, req);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 4B. Columnar Delta + Frame-of-Reference (Lossless 128-Element Blocks)
// ---------------------------------------------------------------------------

static void dfor_meta_range(const uint32_t *src, uint64_t n_elems,
                            bm_codec_dfor_block *blocks, uint64_t start_blk,
                            uint64_t end_blk)
{
    for (uint64_t b = start_blk; b < end_blk; b++) {
        const uint64_t base_idx = b * 128ull;
        const uint32_t cnt =
            (n_elems - base_idx >= 128ull) ? 128u : (uint32_t)(n_elems - base_idx);
        const uint32_t *p = src + base_idx;
        const uint32_t base = p[0];
        uint32_t min_d = 0u;
        uint32_t bw = 0u;
        if (cnt > 1u) {
            uint32_t mn = UINT32_MAX;
            uint32_t mx = 0u;
            if (cnt == 128u) {
                uint32x4_t vmin_v = vdupq_n_u32(UINT32_MAX);
                uint32x4_t vmax_v = vdupq_n_u32(0u);
                uint32x4_t prev = vld1q_u32(p);
                // First group: elements 1, 2, 3 (replicate d1 into slot 0).
                const uint32_t d1 = p[1] - p[0];
                const uint32_t d2 = p[2] - p[1];
                const uint32_t d3 = p[3] - p[2];
                const uint32_t first4[4] = {d1, d1, d2, d3};
                const uint32x4_t df = vld1q_u32(first4);
                vmin_v = vminq_u32(vmin_v, df);
                vmax_v = vmaxq_u32(vmax_v, df);
                for (uint32_t g = 1u; g < 32u; g++) {
                    const uint32x4_t cur = vld1q_u32(p + g * 4u);
                    const uint32x4_t sh = vextq_u32(prev, cur, 3);
                    const uint32x4_t dv = vsubq_u32(cur, sh);
                    vmin_v = vminq_u32(vmin_v, dv);
                    vmax_v = vmaxq_u32(vmax_v, dv);
                    prev = cur;
                }
                mn = vminvq_u32(vmin_v);
                mx = vmaxvq_u32(vmax_v);
            } else {
                for (uint32_t i = 1u; i < cnt; i++) {
                    const uint32_t d = p[i] - p[i - 1u];
                    if (d < mn) {
                        mn = d;
                    }
                    if (d > mx) {
                        mx = d;
                    }
                }
            }
            min_d = mn;
            const uint32_t span = mx - mn;
            bw = (span == 0u) ? 0u : (32u - (uint32_t)__builtin_clz(span));
        }
        blocks[b].byte_offset = 0ull;
        blocks[b].base = base;
        blocks[b].min_delta = min_d;
        blocks[b].bit_width = bw;
        blocks[b].elem_count = cnt;
    }
}

static void dfor_pack_range(const uint32_t *src, uint64_t n_elems,
                            const bm_codec_dfor_block *blocks,
                            uint8_t *payload_out, uint64_t start_blk,
                            uint64_t end_blk)
{
    (void)n_elems;
    for (uint64_t b = start_blk; b < end_blk; b++) {
        const uint32_t bw = blocks[b].bit_width;
        if (bw == 0u) {
            continue;
        }
        const uint32_t cnt = blocks[b].elem_count;
        const uint32_t min_d = blocks[b].min_delta;
        const uint32_t *p = src + b * 128ull;
        uint32_t adj[128];
        adj[0] = 0u;
        if (cnt == 128u) {
            const uint32x4_t vmin = vdupq_n_u32(min_d);
            uint32x4_t prev = vld1q_u32(p);
            adj[1] = (p[1] - p[0]) - min_d;
            adj[2] = (p[2] - p[1]) - min_d;
            adj[3] = (p[3] - p[2]) - min_d;
            for (uint32_t g = 1u; g < 32u; g++) {
                const uint32x4_t cur = vld1q_u32(p + g * 4u);
                const uint32x4_t sh = vextq_u32(prev, cur, 3);
                const uint32x4_t av = vsubq_u32(vsubq_u32(cur, sh), vmin);
                vst1q_u32(adj + g * 4u, av);
                prev = cur;
            }
        } else {
            for (uint32_t i = 1u; i < cnt; i++) {
                adj[i] = (p[i] - p[i - 1u]) - min_d;
            }
            for (uint32_t i = cnt; i < 128u; i++) {
                adj[i] = 0u;
            }
        }
        uint32_t tmp_out[128];
        bitpack_enc_one_block(adj, tmp_out, bw);
        memcpy(payload_out + blocks[b].byte_offset, tmp_out, (size_t)bw * 16u);
    }
}

static bm_status dfor_dec_range(const bm_codec_dfor_block *blocks,
                                const uint8_t *payload, size_t payload_bytes,
                                uint64_t n_elems, uint32_t *dst_out,
                                uint64_t start_blk, uint64_t end_blk)
{
    const uint32x4_t z4 = vdupq_n_u32(0u);
    for (uint64_t b = start_blk; b < end_blk; b++) {
        const uint64_t base_idx = b * 128ull;
        const uint32_t expect_cnt =
            (n_elems - base_idx >= 128ull) ? 128u : (uint32_t)(n_elems - base_idx);
        const bm_codec_dfor_block blk = blocks[b];
        if (blk.elem_count != expect_cnt ||
            blk.bit_width > BM_CODEC_BITPACK_MAX_WIDTH) {
            return BM_ERR_ARG;
        }
        const uint64_t need = (uint64_t)blk.bit_width * 16ull;
        if (blk.byte_offset > (uint64_t)payload_bytes ||
            need > (uint64_t)payload_bytes - blk.byte_offset) {
            return BM_ERR_ARG;
        }
        uint32_t *out = dst_out + base_idx;
        if (blk.bit_width == 0u) {
            uint32_t acc = blk.base;
            for (uint32_t i = 0u; i < expect_cnt; i++) {
                out[i] = acc;
                acc += blk.min_delta;
            }
            continue;
        }
        uint32_t tmp_in[128];
        uint32_t adj[128];
        memcpy(tmp_in, payload + blk.byte_offset, (size_t)need);
        bitpack_dec_one_block(tmp_in, adj, blk.bit_width);
        if (expect_cnt == 128u) {
            const uint32x4_t vmin = vdupq_n_u32(blk.min_delta);
            // Group 0: slot 0 starts at base, slots 1..3 add min_delta.
            const uint32_t g0[4] = {
                blk.base,
                adj[1] + blk.min_delta,
                adj[2] + blk.min_delta,
                adj[3] + blk.min_delta,
            };
            uint32x4_t v = vld1q_u32(g0);
            v = vaddq_u32(v, vextq_u32(z4, v, 3));
            v = vaddq_u32(v, vextq_u32(z4, v, 2));
            vst1q_u32(out, v);
            uint32_t last_val = out[3];
            for (uint32_t g = 1u; g < 32u; g++) {
                uint32x4_t u = vaddq_u32(vld1q_u32(adj + g * 4u), vmin);
                u = vaddq_u32(u, vextq_u32(z4, u, 3));
                u = vaddq_u32(u, vextq_u32(z4, u, 2));
                u = vaddq_u32(u, vdupq_n_u32(last_val));
                vst1q_u32(out + g * 4u, u);
                last_val = out[g * 4u + 3u];
            }
        } else {
            uint32_t acc = blk.base;
            out[0] = acc;
            for (uint32_t i = 1u; i < expect_cnt; i++) {
                acc += blk.min_delta + adj[i];
                out[i] = acc;
            }
        }
    }
    return BM_OK;
}

typedef struct dfor_par_ctx {
    const uint32_t *src;
    bm_codec_dfor_block *blocks_rw;
    const bm_codec_dfor_block *blocks_ro;
    uint8_t *payload_rw;
    const uint8_t *payload_ro;
    size_t payload_bytes;
    uint32_t *dst;
    uint64_t n_elems;
    uint64_t start_blk;
    uint64_t n_blks;
    uint32_t parts;
    int phase; // 0 = meta, 1 = pack, 2 = decode
    _Atomic uint32_t failed;
} dfor_par_ctx;

static void dfor_par_worker(void *arg, uint32_t idx)
{
    dfor_par_ctx *ctx = (dfor_par_ctx *)arg;
    const uint64_t lo = ctx->start_blk +
                        (ctx->n_blks * (uint64_t)idx) / (uint64_t)ctx->parts;
    const uint64_t hi = ctx->start_blk +
                        (ctx->n_blks * (uint64_t)(idx + 1u)) /
                            (uint64_t)ctx->parts;
    if (ctx->phase == 0) {
        dfor_meta_range(ctx->src, ctx->n_elems, ctx->blocks_rw, lo, hi);
    } else if (ctx->phase == 1) {
        dfor_pack_range(ctx->src, ctx->n_elems, ctx->blocks_ro, ctx->payload_rw,
                        lo, hi);
    } else {
        if (dfor_dec_range(ctx->blocks_ro, ctx->payload_ro, ctx->payload_bytes,
                           ctx->n_elems, ctx->dst, lo, hi) != BM_OK) {
            atomic_store_explicit(&ctx->failed, 1u, memory_order_relaxed);
        }
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_codec_delta_for_meta_slice(const uint32_t *src, uint64_t n_elems,
                                  bm_codec_dfor_block *blocks_out,
                                  uint64_t start_blk, uint64_t end_blk,
                                  uint32_t threads)
{
    if (start_blk >= end_blk) {
        return;
    }
    const uint64_t nb = end_blk - start_blk;
    uint32_t nt = codec_resolve_threads(threads);
    if (nt <= 1u || nb < CODEC_BITPACK_PAR_MIN_BLOCKS) {
        dfor_meta_range(src, n_elems, blocks_out, start_blk, end_blk);
        return;
    }
    if ((uint64_t)nt > nb) {
        nt = (uint32_t)nb;
    }
    dfor_par_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.src = src;
    ctx.blocks_rw = blocks_out;
    ctx.n_elems = n_elems;
    ctx.start_blk = start_blk;
    ctx.n_blks = nb;
    ctx.parts = nt;
    ctx.phase = 0;
    bm_sme_pool_run(dfor_par_worker, &ctx, nt);
}

__attribute__((visibility("hidden"))) void
bm_cpu_codec_delta_for_pack_slice(const uint32_t *src, uint64_t n_elems,
                                  const bm_codec_dfor_block *blocks,
                                  uint8_t *payload_out, uint64_t start_blk,
                                  uint64_t end_blk, uint32_t threads)
{
    if (start_blk >= end_blk) {
        return;
    }
    const uint64_t nb = end_blk - start_blk;
    uint32_t nt = codec_resolve_threads(threads);
    if (nt <= 1u || nb < CODEC_BITPACK_PAR_MIN_BLOCKS) {
        dfor_pack_range(src, n_elems, blocks, payload_out, start_blk, end_blk);
        return;
    }
    if ((uint64_t)nt > nb) {
        nt = (uint32_t)nb;
    }
    dfor_par_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.src = src;
    ctx.blocks_ro = blocks;
    ctx.payload_rw = payload_out;
    ctx.n_elems = n_elems;
    ctx.start_blk = start_blk;
    ctx.n_blks = nb;
    ctx.parts = nt;
    ctx.phase = 1;
    bm_sme_pool_run(dfor_par_worker, &ctx, nt);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_codec_delta_for_decode_slice(const bm_codec_dfor_block *blocks,
                                    const uint8_t *payload,
                                    size_t payload_bytes, uint64_t n_elems,
                                    uint32_t *dst_out, uint64_t start_blk,
                                    uint64_t end_blk, uint32_t threads)
{
    if (start_blk >= end_blk) {
        return BM_OK;
    }
    const uint64_t nb = end_blk - start_blk;
    uint32_t nt = codec_resolve_threads(threads);
    if (nt <= 1u || nb < CODEC_BITPACK_PAR_MIN_BLOCKS) {
        return dfor_dec_range(blocks, payload, payload_bytes, n_elems, dst_out,
                              start_blk, end_blk);
    }
    if ((uint64_t)nt > nb) {
        nt = (uint32_t)nb;
    }
    dfor_par_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.blocks_ro = blocks;
    ctx.payload_ro = payload;
    ctx.payload_bytes = payload_bytes;
    ctx.dst = dst_out;
    ctx.n_elems = n_elems;
    ctx.start_blk = start_blk;
    ctx.n_blks = nb;
    ctx.parts = nt;
    ctx.phase = 2;
    atomic_init(&ctx.failed, 0u);
    bm_sme_pool_run(dfor_par_worker, &ctx, nt);
    return atomic_load_explicit(&ctx.failed, memory_order_relaxed) != 0u
               ? BM_ERR_ARG
               : BM_OK;
}

bm_status bm_cpu_codec_delta_for_encode(const uint32_t *src, uint64_t n_elems,
                                        bm_codec_dfor_block *blocks_out,
                                        void *payload_out, size_t payload_cap,
                                        uint64_t *payload_bytes_out,
                                        const bm_codec_params *params)
{
    bm_status st = bm_codec_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (n_elems == 0ull) {
        if (payload_bytes_out != NULL) {
            *payload_bytes_out = 0ull;
        }
        return BM_OK;
    }
    const uint64_t nb = bm_codec_delta_for_blocks(n_elems);
    uint64_t src_bytes = 0ull;
    uint64_t blk_bytes = 0ull;
    if (codec_mul_u64_ovf(n_elems, 4ull, &src_bytes) ||
        codec_mul_u64_ovf(nb, sizeof(bm_codec_dfor_block), &blk_bytes)) {
        return BM_ERR_RANGE;
    }
    if (src == NULL || blocks_out == NULL ||
        (payload_cap > 0u && payload_out == NULL)) {
        return BM_ERR_ARG;
    }
    if (codec_ranges_overlap(src, (size_t)src_bytes, blocks_out,
                             (size_t)blk_bytes) ||
        codec_ranges_overlap(src, (size_t)src_bytes, payload_out,
                             payload_cap) ||
        codec_ranges_overlap(blocks_out, (size_t)blk_bytes, payload_out,
                             payload_cap)) {
        return BM_ERR_ARG;
    }

    const uint32_t req = (params != NULL) ? params->threads : 0u;
    bm_cpu_codec_delta_for_meta_slice(src, n_elems, blocks_out, 0ull, nb, req);

    uint64_t off = 0ull;
    for (uint64_t b = 0ull; b < nb; b++) {
        blocks_out[b].byte_offset = off;
        off += (uint64_t)blocks_out[b].bit_width * 16ull;
    }
    if (off > (uint64_t)payload_cap || (off > 0ull && payload_out == NULL)) {
        return BM_ERR_ARG;
    }
    if (off > 0ull) {
        bm_cpu_codec_delta_for_pack_slice(src, n_elems, blocks_out,
                                          (uint8_t *)payload_out, 0ull, nb,
                                          req);
    }
    if (payload_bytes_out != NULL) {
        *payload_bytes_out = off;
    }
    return BM_OK;
}

bm_status bm_cpu_codec_delta_for_decode(const bm_codec_dfor_block *blocks,
                                        const void *payload,
                                        size_t payload_bytes, uint64_t n_elems,
                                        uint32_t *dst_out,
                                        const bm_codec_params *params)
{
    bm_status st = bm_codec_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (n_elems == 0ull) {
        return BM_OK;
    }
    const uint64_t nb = bm_codec_delta_for_blocks(n_elems);
    uint64_t dst_bytes = 0ull;
    uint64_t blk_bytes = 0ull;
    if (codec_mul_u64_ovf(n_elems, 4ull, &dst_bytes) ||
        codec_mul_u64_ovf(nb, sizeof(bm_codec_dfor_block), &blk_bytes)) {
        return BM_ERR_RANGE;
    }
    if (blocks == NULL || dst_out == NULL ||
        (payload_bytes > 0u && payload == NULL)) {
        return BM_ERR_ARG;
    }
    if (codec_ranges_overlap(blocks, (size_t)blk_bytes, dst_out,
                             (size_t)dst_bytes) ||
        codec_ranges_overlap(payload, payload_bytes, dst_out,
                             (size_t)dst_bytes)) {
        return BM_ERR_ARG;
    }
    const uint32_t req = (params != NULL) ? params->threads : 0u;
    return bm_cpu_codec_delta_for_decode_slice(blocks, (const uint8_t *)payload,
                                               payload_bytes, n_elems, dst_out,
                                               0ull, nb, req);
}

// ---------------------------------------------------------------------------
// 4C. Exact Parquet BYTE_STREAM_SPLIT (NEON vld4q_u8 / vst4q_u8)
// ---------------------------------------------------------------------------

static void bss_enc_f32_range(const uint8_t *src, uint8_t *dst, uint64_t n,
                              uint64_t lo, uint64_t hi)
{
    uint8_t *d0 = dst + 0ull * n + lo;
    uint8_t *d1 = dst + 1ull * n + lo;
    uint8_t *d2 = dst + 2ull * n + lo;
    uint8_t *d3 = dst + 3ull * n + lo;
    const uint8_t *s = src + lo * 4ull;
    uint64_t i = lo;
    while (i + 64ull <= hi) {
        uint8x16x4_t a = vld4q_u8(s);
        uint8x16x4_t b = vld4q_u8(s + 64);
        uint8x16x4_t c = vld4q_u8(s + 128);
        uint8x16x4_t d = vld4q_u8(s + 192);
        vst1q_u8(d0, a.val[0]);
        vst1q_u8(d0 + 16, b.val[0]);
        vst1q_u8(d0 + 32, c.val[0]);
        vst1q_u8(d0 + 48, d.val[0]);
        vst1q_u8(d1, a.val[1]);
        vst1q_u8(d1 + 16, b.val[1]);
        vst1q_u8(d1 + 32, c.val[1]);
        vst1q_u8(d1 + 48, d.val[1]);
        vst1q_u8(d2, a.val[2]);
        vst1q_u8(d2 + 16, b.val[2]);
        vst1q_u8(d2 + 32, c.val[2]);
        vst1q_u8(d2 + 48, d.val[2]);
        vst1q_u8(d3, a.val[3]);
        vst1q_u8(d3 + 16, b.val[3]);
        vst1q_u8(d3 + 32, c.val[3]);
        vst1q_u8(d3 + 48, d.val[3]);
        s += 256;
        d0 += 64;
        d1 += 64;
        d2 += 64;
        d3 += 64;
        i += 64ull;
    }
    while (i + 16ull <= hi) {
        uint8x16x4_t a = vld4q_u8(s);
        vst1q_u8(d0, a.val[0]);
        vst1q_u8(d1, a.val[1]);
        vst1q_u8(d2, a.val[2]);
        vst1q_u8(d3, a.val[3]);
        s += 64;
        d0 += 16;
        d1 += 16;
        d2 += 16;
        d3 += 16;
        i += 16ull;
    }
    while (i < hi) {
        *d0++ = s[0];
        *d1++ = s[1];
        *d2++ = s[2];
        *d3++ = s[3];
        s += 4;
        i++;
    }
}

static void bss_dec_f32_range(const uint8_t *src, uint8_t *dst, uint64_t n,
                              uint64_t lo, uint64_t hi)
{
    const uint8_t *s0 = src + 0ull * n + lo;
    const uint8_t *s1 = src + 1ull * n + lo;
    const uint8_t *s2 = src + 2ull * n + lo;
    const uint8_t *s3 = src + 3ull * n + lo;
    uint8_t *d = dst + lo * 4ull;
    uint64_t i = lo;
    while (i + 64ull <= hi) {
        uint8x16x4_t a = {{vld1q_u8(s0), vld1q_u8(s1), vld1q_u8(s2),
                           vld1q_u8(s3)}};
        uint8x16x4_t b = {{vld1q_u8(s0 + 16), vld1q_u8(s1 + 16),
                           vld1q_u8(s2 + 16), vld1q_u8(s3 + 16)}};
        uint8x16x4_t c = {{vld1q_u8(s0 + 32), vld1q_u8(s1 + 32),
                           vld1q_u8(s2 + 32), vld1q_u8(s3 + 32)}};
        uint8x16x4_t e = {{vld1q_u8(s0 + 48), vld1q_u8(s1 + 48),
                           vld1q_u8(s2 + 48), vld1q_u8(s3 + 48)}};
        vst4q_u8(d, a);
        vst4q_u8(d + 64, b);
        vst4q_u8(d + 128, c);
        vst4q_u8(d + 192, e);
        s0 += 64;
        s1 += 64;
        s2 += 64;
        s3 += 64;
        d += 256;
        i += 64ull;
    }
    while (i + 16ull <= hi) {
        uint8x16x4_t a = {{vld1q_u8(s0), vld1q_u8(s1), vld1q_u8(s2),
                           vld1q_u8(s3)}};
        vst4q_u8(d, a);
        s0 += 16;
        s1 += 16;
        s2 += 16;
        s3 += 16;
        d += 64;
        i += 16ull;
    }
    while (i < hi) {
        d[0] = *s0++;
        d[1] = *s1++;
        d[2] = *s2++;
        d[3] = *s3++;
        d += 4;
        i++;
    }
}

static void bss_enc_f64_range(const uint8_t *src, uint8_t *dst, uint64_t n,
                              uint64_t lo, uint64_t hi)
{
    uint8_t *ds[8];
    for (int k = 0; k < 8; k++) {
        ds[k] = dst + (uint64_t)k * n + lo;
    }
    const uint8_t *s = src + lo * 8ull;
    uint64_t i = lo;
    while (i + 16ull <= hi) {
        // Two vld4q_u8 loads cover 16 doubles (128 bytes):
        // p.val[k] holds bytes (k, k+4) of doubles 0..7; q.val[k] holds 8..15.
        uint8x16x4_t p = vld4q_u8(s);
        uint8x16x4_t q = vld4q_u8(s + 64);
        vst1q_u8(ds[0], vuzp1q_u8(p.val[0], q.val[0]));
        vst1q_u8(ds[4], vuzp2q_u8(p.val[0], q.val[0]));
        vst1q_u8(ds[1], vuzp1q_u8(p.val[1], q.val[1]));
        vst1q_u8(ds[5], vuzp2q_u8(p.val[1], q.val[1]));
        vst1q_u8(ds[2], vuzp1q_u8(p.val[2], q.val[2]));
        vst1q_u8(ds[6], vuzp2q_u8(p.val[2], q.val[2]));
        vst1q_u8(ds[3], vuzp1q_u8(p.val[3], q.val[3]));
        vst1q_u8(ds[7], vuzp2q_u8(p.val[3], q.val[3]));
        s += 128;
        for (int k = 0; k < 8; k++) {
            ds[k] += 16;
        }
        i += 16ull;
    }
    while (i < hi) {
        for (int k = 0; k < 8; k++) {
            *ds[k]++ = s[k];
        }
        s += 8;
        i++;
    }
}

static void bss_dec_f64_range(const uint8_t *src, uint8_t *dst, uint64_t n,
                              uint64_t lo, uint64_t hi)
{
    const uint8_t *ss[8];
    for (int k = 0; k < 8; k++) {
        ss[k] = src + (uint64_t)k * n + lo;
    }
    uint8_t *d = dst + lo * 8ull;
    uint64_t i = lo;
    while (i + 16ull <= hi) {
        uint8x16_t b0 = vld1q_u8(ss[0]);
        uint8x16_t b1 = vld1q_u8(ss[1]);
        uint8x16_t b2 = vld1q_u8(ss[2]);
        uint8x16_t b3 = vld1q_u8(ss[3]);
        uint8x16_t b4 = vld1q_u8(ss[4]);
        uint8x16_t b5 = vld1q_u8(ss[5]);
        uint8x16_t b6 = vld1q_u8(ss[6]);
        uint8x16_t b7 = vld1q_u8(ss[7]);
        uint8x16x4_t p = {{vzip1q_u8(b0, b4), vzip1q_u8(b1, b5),
                           vzip1q_u8(b2, b6), vzip1q_u8(b3, b7)}};
        uint8x16x4_t q = {{vzip2q_u8(b0, b4), vzip2q_u8(b1, b5),
                           vzip2q_u8(b2, b6), vzip2q_u8(b3, b7)}};
        vst4q_u8(d, p);
        vst4q_u8(d + 64, q);
        for (int k = 0; k < 8; k++) {
            ss[k] += 16;
        }
        d += 128;
        i += 16ull;
    }
    while (i < hi) {
        for (int k = 0; k < 8; k++) {
            d[k] = *ss[k]++;
        }
        d += 8;
        i++;
    }
}

typedef struct bss_par_ctx {
    const uint8_t *src;
    uint8_t *dst;
    uint64_t n_elems;
    uint64_t start_elem;
    uint64_t count;
    bm_codec_bss_dtype dtype;
    uint32_t parts;
    int is_decode;
} bss_par_ctx;

static void bss_par_worker(void *arg, uint32_t idx)
{
    bss_par_ctx *ctx = (bss_par_ctx *)arg;
    const uint64_t lo_off =
        ((ctx->count * (uint64_t)idx) / (uint64_t)ctx->parts) & ~127ull;
    const uint64_t hi_off =
        (idx + 1u == ctx->parts)
            ? ctx->count
            : (((ctx->count * (uint64_t)(idx + 1u)) / (uint64_t)ctx->parts) &
               ~127ull);
    const uint64_t lo = ctx->start_elem + lo_off;
    const uint64_t hi = ctx->start_elem + hi_off;
    if (lo >= hi) {
        return;
    }
    if (ctx->dtype == BM_CODEC_BSS_F32) {
        if (ctx->is_decode) {
            bss_dec_f32_range(ctx->src, ctx->dst, ctx->n_elems, lo, hi);
        } else {
            bss_enc_f32_range(ctx->src, ctx->dst, ctx->n_elems, lo, hi);
        }
    } else {
        if (ctx->is_decode) {
            bss_dec_f64_range(ctx->src, ctx->dst, ctx->n_elems, lo, hi);
        } else {
            bss_enc_f64_range(ctx->src, ctx->dst, ctx->n_elems, lo, hi);
        }
    }
}

__attribute__((visibility("hidden"))) void
bm_cpu_codec_bss_encode_slice(const uint8_t *src, uint64_t n_elems,
                              bm_codec_bss_dtype dtype, uint8_t *dst_out,
                              uint64_t start_elem, uint64_t end_elem,
                              uint32_t threads)
{
    if (start_elem >= end_elem) {
        return;
    }
    const uint64_t cnt = end_elem - start_elem;
    const uint64_t elem_b = (dtype == BM_CODEC_BSS_F64) ? 8ull : 4ull;
    uint32_t nt = codec_resolve_threads(threads);
    if (nt <= 1u || cnt * elem_b < CODEC_BSS_PAR_MIN_BYTES) {
        if (dtype == BM_CODEC_BSS_F32) {
            bss_enc_f32_range(src, dst_out, n_elems, start_elem, end_elem);
        } else {
            bss_enc_f64_range(src, dst_out, n_elems, start_elem, end_elem);
        }
        return;
    }
    bss_par_ctx ctx = {src, dst_out, n_elems, start_elem, cnt, dtype, nt, 0};
    bm_sme_pool_run(bss_par_worker, &ctx, nt);
}

__attribute__((visibility("hidden"))) void
bm_cpu_codec_bss_decode_slice(const uint8_t *src, uint64_t n_elems,
                              bm_codec_bss_dtype dtype, uint8_t *dst_out,
                              uint64_t start_elem, uint64_t end_elem,
                              uint32_t threads)
{
    if (start_elem >= end_elem) {
        return;
    }
    const uint64_t cnt = end_elem - start_elem;
    const uint64_t elem_b = (dtype == BM_CODEC_BSS_F64) ? 8ull : 4ull;
    uint32_t nt = codec_resolve_threads(threads);
    if (nt <= 1u || cnt * elem_b < CODEC_BSS_PAR_MIN_BYTES) {
        if (dtype == BM_CODEC_BSS_F32) {
            bss_dec_f32_range(src, dst_out, n_elems, start_elem, end_elem);
        } else {
            bss_dec_f64_range(src, dst_out, n_elems, start_elem, end_elem);
        }
        return;
    }
    bss_par_ctx ctx = {src, dst_out, n_elems, start_elem, cnt, dtype, nt, 1};
    bm_sme_pool_run(bss_par_worker, &ctx, nt);
}

static bm_status bss_check_common(const void *src, uint64_t n_elems,
                                  bm_codec_bss_dtype dtype, void *dst_out,
                                  const bm_codec_params *params)
{
    bm_status st = bm_codec_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (dtype != BM_CODEC_BSS_F32 && dtype != BM_CODEC_BSS_F64) {
        return BM_ERR_ARG;
    }
    if (n_elems == 0ull) {
        return BM_OK;
    }
    const uint64_t eb = (dtype == BM_CODEC_BSS_F64) ? 8ull : 4ull;
    uint64_t total_bytes = 0ull;
    if (codec_mul_u64_ovf(n_elems, eb, &total_bytes)) {
        return BM_ERR_RANGE;
    }
    if (src == NULL || dst_out == NULL) {
        return BM_ERR_ARG;
    }
    if (codec_ranges_overlap(src, (size_t)total_bytes, dst_out,
                             (size_t)total_bytes)) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_cpu_codec_bss_encode(const void *src, uint64_t n_elems,
                                  bm_codec_bss_dtype dtype, void *dst_out,
                                  const bm_codec_params *params)
{
    bm_status st = bss_check_common(src, n_elems, dtype, dst_out, params);
    if (st != BM_OK || n_elems == 0ull) {
        return st;
    }
    const uint32_t req = (params != NULL) ? params->threads : 0u;
    bm_cpu_codec_bss_encode_slice((const uint8_t *)src, n_elems, dtype,
                                  (uint8_t *)dst_out, 0ull, n_elems, req);
    return BM_OK;
}

bm_status bm_cpu_codec_bss_decode(const void *src, uint64_t n_elems,
                                  bm_codec_bss_dtype dtype, void *dst_out,
                                  const bm_codec_params *params)
{
    bm_status st = bss_check_common(src, n_elems, dtype, dst_out, params);
    if (st != BM_OK || n_elems == 0ull) {
        return st;
    }
    const uint32_t req = (params != NULL) ? params->threads : 0u;
    bm_cpu_codec_bss_decode_slice((const uint8_t *)src, n_elems, dtype,
                                  (uint8_t *)dst_out, 0ull, n_elems, req);
    return BM_OK;
}
