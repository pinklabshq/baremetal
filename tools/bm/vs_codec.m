// SPDX-License-Identifier: Apache-2.0
#import <Accelerate/Accelerate.h>
#import <CommonCrypto/CommonDigest.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <compression.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/codec.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define CVS_CPU_THREADS 10u
#define CVS_TRIAL_SAMPLES 5
#define CVS_TRIAL_WARM_NS 12000000ull
#define CVS_MAX_CANDS 6
#define CVS_VDSP_TILE 16384u

typedef enum cvs_kind {
    CVS_HETERO_BLAKE3 = 0,
    CVS_CPU_CRC32C = 1,
    CVS_HETERO_LZ4_ENC = 2,
    CVS_HETERO_LZ4_DEC = 3,
    CVS_HETERO_BITPACK_U32 = 4,
    CVS_HETERO_BSS_F32 = 5,
} cvs_kind;

typedef enum cvs_cand_id {
    CC_SHA256_MERKLE_10C = 0,
    CC_SHA256_1T = 1,
    CC_CRC_S8_10C = 2,
    CC_CRC_S4_10C = 3,
    CC_CRC_S8_1T = 4,
    CC_LZ4_ENC_10C = 5,
    CC_LZ4_ENC_1T = 6,
    CC_LZ4_DEC_10C = 7,
    CC_LZ4_DEC_1T = 8,
    CC_BP_10C = 9,
    CC_BP_1T = 10,
    CC_VIMAGE_10C = 11,
    CC_VIMAGE_AUTO = 12,
    CC_VDSP_MTRANS_10C = 13,
    CC_BSS_10C = 14,
    CC_BSS_1T = 15,
} cvs_cand_id;

static id<MTLDevice> g_cvs_dev;
static id<MTLCommandQueue> g_cvs_q;
static uint32_t g_crc_s8_tab[8][256];
static int g_crc_s8_ready = 0;

static void cvs_init_crc_tables(void)
{
    if (g_crc_s8_ready) {
        return;
    }
    for (uint32_t i = 0u; i < 256u; i++) {
        uint32_t c = i;
        for (int b = 0; b < 8; b++) {
            c = (c >> 1) ^ ((c & 1u) ? 0x82F63B78u : 0u);
        }
        g_crc_s8_tab[0][i] = c;
    }
    for (int s = 1; s < 8; s++) {
        for (uint32_t i = 0u; i < 256u; i++) {
            uint32_t prev = g_crc_s8_tab[s - 1][i];
            g_crc_s8_tab[s][i] = (prev >> 8) ^ g_crc_s8_tab[0][prev & 0xFFu];
        }
    }
    g_crc_s8_ready = 1;
}

static bm_status cvs_open_metal(char *message, size_t message_size)
{
    if (g_cvs_dev != nil) {
        return BM_OK;
    }
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        snprintf(message, message_size, "this machine has no Metal device");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    if (q == nil) {
        snprintf(message, message_size, "Metal refused command queue");
        return BM_ERR_METAL;
    }
    g_cvs_dev = dev;
    g_cvs_q = q;
    return BM_OK;
}

static inline uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static double shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static void fill_realistic_corpus(uint8_t *buf, size_t n, uint64_t seed)
{
    static const char kJson[] =
        "{\"ts\":1734201600,\"node\":\"m4pro-07\",\"region\":\"us-west-2\","
        "\"service\":\"telemetry-ingest\",\"status\":200,\"latency_us\":148,"
        "\"bytes_in\":65536,\"bytes_out\":24512,\"ok\":true}\n";
    const size_t jlen = sizeof(kJson) - 1u;
    uint64_t st = seed;
    size_t i = 0u;
    while (i < n) {
        const uint32_t seg_kind = (uint32_t)((i >> 14) % 5u);
        const size_t seg = (n - i < 16384u) ? (n - i) : 16384u;
        if (seg_kind <= 1u) {
            // Structured JSON logs with variable timestamps & request metrics.
            for (size_t j = 0u; j < seg; j++) {
                uint8_t c = (uint8_t)kJson[j % jlen];
                if (c >= '0' && c <= '9' && ((j & 3u) == 0u)) {
                    c = (uint8_t)('0' + (splitmix64(&st) % 10u));
                }
                buf[i + j] = c;
            }
        } else if (seg_kind <= 3u) {
            // Columnar telemetry records with shared prefixes & jittered values.
            for (size_t j = 0u; j < seg; j += 8u) {
                const uint64_t r = splitmix64(&st);
                const uint32_t ts = 0x675E0000u + (uint32_t)((i + j) >> 3);
                const uint32_t val =
                    0x41200000u + (uint32_t)((r & 0x3Fu) << 10) +
                    (uint32_t)((r >> 16) & 0xFFu);
                const size_t rem = seg - j;
                if (rem >= 8u) {
                    memcpy(buf + i + j, &ts, 4u);
                    memcpy(buf + i + j + 4u, &val, 4u);
                } else {
                    memcpy(buf + i + j, &ts, rem > 4u ? 4u : rem);
                }
            }
        } else {
            // High-entropy random payload segment (20% incompressible).
            for (size_t j = 0u; j + 8u <= seg; j += 8u) {
                uint64_t r = splitmix64(&st);
                memcpy(buf + i + j, &r, 8u);
            }
            for (size_t j = (seg & ~(size_t)7u); j < seg; j++) {
                buf[i + j] = (uint8_t)splitmix64(&st);
            }
        }
        i += seg;
    }
}

static void fill_realistic_u32(uint32_t *buf, uint64_t n, uint32_t bw,
                               uint64_t seed)
{
    uint64_t st = seed;
    const uint32_t mask = (bw == 32u) ? 0xFFFFFFFFu : ((1u << bw) - 1u);
    for (uint64_t i = 0ull; i < n; i++) {
        uint64_t r = splitmix64(&st);
        uint32_t v = ((i & 3ull) == 0ull)
                         ? (uint32_t)((i * 2654435761ull) >> 16)
                         : (uint32_t)r;
        buf[i] = v & mask;
    }
}

static void fill_realistic_f32(float *buf, uint64_t n, uint64_t seed)
{
    uint64_t st = seed;
    for (uint64_t i = 0ull; i < n; i++) {
        const double x = (double)(i & 65535ull) * 0.0015;
        const double noise =
            ((double)(int32_t)(splitmix64(&st) & 0xFFFFu) - 32768.0) * 1e-4;
        buf[i] = (float)(12.5 * sin(x) + 3.25 * cos(x * 0.37) + noise);
    }
}

// ---------------------------------------------------------------------------
// Apple & 10-Core GCD Baseline Implementations (Zero Malloc in Timed Loops!)
// ---------------------------------------------------------------------------

static void base_sha256_merkle_10c_pp(const uint8_t *data, size_t n,
                                      uint8_t *cv_a, uint8_t *cv_b,
                                      uint8_t out_dig[32])
{
    if (n <= 1024u) {
        CC_SHA256(data, (CC_LONG)n, out_dig);
        return;
    }
    const size_t n_chunks = (n + 1023u) >> 10;
    dispatch_queue_t gq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(CVS_CPU_THREADS, gq, ^(size_t t) {
        const size_t lo = (n_chunks * t) / CVS_CPU_THREADS;
        const size_t hi = (n_chunks * (t + 1u)) / CVS_CPU_THREADS;
        for (size_t c = lo; c < hi; c++) {
            const size_t off = c << 10;
            const size_t len = (n - off > 1024u) ? 1024u : (n - off);
            CC_SHA256(data + off, (CC_LONG)len, cv_a + c * 32u);
        }
    });
    uint8_t *src = cv_a;
    uint8_t *dst = cv_b;
    size_t cur = n_chunks;
    while (cur > 1u) {
        const size_t pairs = cur >> 1;
        const size_t has_odd = cur & 1u;
        if (pairs >= 64u) {
            uint8_t *s = src;
            uint8_t *d = dst;
            dispatch_apply(CVS_CPU_THREADS, gq, ^(size_t t) {
                const size_t lo = (pairs * t) / CVS_CPU_THREADS;
                const size_t hi = (pairs * (t + 1u)) / CVS_CPU_THREADS;
                for (size_t i = lo; i < hi; i++) {
                    CC_SHA256(s + i * 64u, 64u, d + i * 32u);
                }
            });
        } else {
            for (size_t i = 0u; i < pairs; i++) {
                CC_SHA256(src + i * 64u, 64u, dst + i * 32u);
            }
        }
        if (has_odd) {
            memcpy(dst + pairs * 32u, src + (cur - 1u) * 32u, 32u);
        }
        uint8_t *tmp = src;
        src = dst;
        dst = tmp;
        cur = pairs + has_odd;
    }
    memcpy(out_dig, src, 32u);
}

static void base_sha256_1t(const uint8_t *data, size_t n, uint8_t out_dig[32])
{
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    size_t off = 0u;
    while (off < n) {
        const size_t step = (n - off > 0x40000000u) ? 0x40000000u : (n - off);
        CC_SHA256_Update(&ctx, data + off, (CC_LONG)step);
        off += step;
    }
    CC_SHA256_Final(out_dig, &ctx);
}

static uint32_t crc32c_s8_serial(const uint8_t *p, size_t n)
{
    uint32_t c = 0xFFFFFFFFu;
    while (n >= 8u) {
        uint32_t lo, hi;
        memcpy(&lo, p, 4u);
        memcpy(&hi, p + 4u, 4u);
        c ^= lo;
        c = g_crc_s8_tab[7][c & 0xFFu] ^
            g_crc_s8_tab[6][(c >> 8) & 0xFFu] ^
            g_crc_s8_tab[5][(c >> 16) & 0xFFu] ^
            g_crc_s8_tab[4][(c >> 24) & 0xFFu] ^
            g_crc_s8_tab[3][hi & 0xFFu] ^
            g_crc_s8_tab[2][(hi >> 8) & 0xFFu] ^
            g_crc_s8_tab[1][(hi >> 16) & 0xFFu] ^
            g_crc_s8_tab[0][(hi >> 24) & 0xFFu];
        p += 8u;
        n -= 8u;
    }
    while (n > 0u) {
        c = g_crc_s8_tab[0][(c ^ *p++) & 0xFFu] ^ (c >> 8);
        n--;
    }
    return ~c;
}

static uint32_t crc32c_s4_serial(const uint8_t *p, size_t n)
{
    uint32_t c = 0xFFFFFFFFu;
    while (n >= 4u) {
        uint32_t w;
        memcpy(&w, p, 4u);
        c ^= w;
        c = g_crc_s8_tab[3][c & 0xFFu] ^
            g_crc_s8_tab[2][(c >> 8) & 0xFFu] ^
            g_crc_s8_tab[1][(c >> 16) & 0xFFu] ^
            g_crc_s8_tab[0][(c >> 24) & 0xFFu];
        p += 4u;
        n -= 4u;
    }
    while (n > 0u) {
        c = g_crc_s8_tab[0][(c ^ *p++) & 0xFFu] ^ (c >> 8);
        n--;
    }
    return ~c;
}

static uint32_t base_crc32c_gcd(const uint8_t *data, size_t n, int use_s8)
{
    uint32_t pc[CVS_CPU_THREADS];
    size_t pl[CVS_CPU_THREADS];
    uint32_t *pc_p = pc;
    size_t *pl_p = pl;
    dispatch_queue_t gq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(CVS_CPU_THREADS, gq, ^(size_t t) {
        const size_t lo = ((n * t) / CVS_CPU_THREADS) & ~(size_t)63u;
        const size_t hi = (t + 1u == CVS_CPU_THREADS)
                              ? n
                              : (((n * (t + 1u)) / CVS_CPU_THREADS) &
                                 ~(size_t)63u);
        const size_t len = hi > lo ? (hi - lo) : 0u;
        pl_p[t] = len;
        pc_p[t] = len > 0u ? (use_s8 ? crc32c_s8_serial(data + lo, len)
                                     : crc32c_s4_serial(data + lo, len))
                           : 0u;
    });
    uint32_t acc = pc[0];
    for (uint32_t t = 1u; t < CVS_CPU_THREADS; t++) {
        if (pl[t] > 0u) {
            acc = bm_codec_crc32c_combine(acc, pc[t], (uint64_t)pl[t]);
        }
    }
    return acc;
}

static void base_bitpack_scalar_range(const uint32_t *src, uint8_t *packed,
                                      uint32_t *dst, uint64_t n_elems,
                                      uint32_t bw, uint64_t start_blk,
                                      uint64_t end_blk)
{
    const uint32_t mask = (bw == 32u) ? 0xFFFFFFFFu : ((1u << bw) - 1u);
    const uint64_t bbytes = (uint64_t)bw * 16ull;
    for (uint64_t b = start_blk; b < end_blk; b++) {
        const uint64_t base = b * 128ull;
        const uint32_t cnt =
            (n_elems - base >= 128ull) ? 128u : (uint32_t)(n_elems - base);
        uint32_t *pw = (uint32_t *)(packed + b * bbytes);
        uint64_t bitbuf = 0ull;
        uint32_t bits = 0u;
        uint32_t widx = 0u;
        for (uint32_t i = 0u; i < 128u; i++) {
            const uint32_t v = (i < cnt) ? (src[base + i] & mask) : 0u;
            bitbuf |= ((uint64_t)v << bits);
            bits += bw;
            if (bits >= 32u) {
                pw[widx++] = (uint32_t)bitbuf;
                bitbuf >>= 32u;
                bits -= 32u;
            }
        }
        // Unpack back to dst[base .. base + cnt)
        bitbuf = 0ull;
        bits = 0u;
        widx = 0u;
        for (uint32_t i = 0u; i < cnt; i++) {
            while (bits < bw) {
                bitbuf |= ((uint64_t)pw[widx++] << bits);
                bits += 32u;
            }
            dst[base + i] = (uint32_t)bitbuf & mask;
            bitbuf >>= bw;
            bits -= bw;
        }
    }
}

static void base_bss_scalar_range(const uint8_t *src, uint8_t *enc,
                                  uint8_t *dec, uint64_t n, uint64_t lo,
                                  uint64_t hi)
{
    uint8_t *e0 = enc + 0ull * n + lo;
    uint8_t *e1 = enc + 1ull * n + lo;
    uint8_t *e2 = enc + 2ull * n + lo;
    uint8_t *e3 = enc + 3ull * n + lo;
    const uint8_t *s = src + lo * 4ull;
    for (uint64_t i = lo; i < hi; i++) {
        *e0++ = s[0];
        *e1++ = s[1];
        *e2++ = s[2];
        *e3++ = s[3];
        s += 4;
    }
    const uint8_t *r0 = enc + 0ull * n + lo;
    const uint8_t *r1 = enc + 1ull * n + lo;
    const uint8_t *r2 = enc + 2ull * n + lo;
    const uint8_t *r3 = enc + 3ull * n + lo;
    uint8_t *d = dec + lo * 4ull;
    for (uint64_t i = lo; i < hi; i++) {
        d[0] = *r0++;
        d[1] = *r1++;
        d[2] = *r2++;
        d[3] = *r3++;
        d += 4;
    }
}

static void base_bss_vimage_strip(const uint8_t *src, uint8_t *enc,
                                  uint8_t *dec, uint64_t n, uint64_t lo,
                                  uint64_t hi, vImage_Flags flags)
{
    const size_t cnt = (size_t)(hi - lo);
    if (cnt == 0u) {
        return;
    }
    size_t h = 1u;
    size_t w = cnt;
    if (flags == kvImageNoFlags && cnt >= 65536u && (cnt & 1023u) == 0u) {
        h = 1024u;
        w = cnt >> 10;
    }
    vImage_Buffer vsrc = {(void *)(src + lo * 4ull), h, w, w * 4u};
    vImage_Buffer vp0 = {enc + 0ull * n + lo, h, w, w};
    vImage_Buffer vp1 = {enc + 1ull * n + lo, h, w, w};
    vImage_Buffer vp2 = {enc + 2ull * n + lo, h, w, w};
    vImage_Buffer vp3 = {enc + 3ull * n + lo, h, w, w};
    vImage_Buffer vdst = {dec + lo * 4ull, h, w, w * 4u};
    vImageConvert_ARGB8888toPlanar8(&vsrc, &vp0, &vp1, &vp2, &vp3, flags);
    vImageConvert_Planar8toARGB8888(&vp0, &vp1, &vp2, &vp3, &vdst, flags);
}

static void base_bss_vdsp_strip(const uint8_t *src, uint8_t *enc, uint8_t *dec,
                                float *f_in, float *f_out, uint64_t n,
                                uint64_t lo, uint64_t hi)
{
    uint64_t pos = lo;
    while (pos < hi) {
        const size_t chunk = (hi - pos > CVS_VDSP_TILE) ? CVS_VDSP_TILE
                                                        : (size_t)(hi - pos);
        // Encode: [chunk x 4] -> [4 x chunk] via vDSP_mtrans
        vDSP_vfltu8(src + pos * 4ull, 1, f_in, 1, chunk * 4u);
        vDSP_mtrans(f_in, 1, f_out, 1, 4u, chunk);
        for (size_t k = 0u; k < 4u; k++) {
            vDSP_vfixu8(f_out + k * chunk, 1, enc + k * n + pos, 1, chunk);
        }
        // Decode: [4 x chunk] -> [chunk x 4] via vDSP_mtrans
        for (size_t k = 0u; k < 4u; k++) {
            vDSP_vfltu8(enc + k * n + pos, 1, f_in + k * chunk, 1, chunk);
        }
        vDSP_mtrans(f_in, 1, f_out, 1, chunk, 4u);
        vDSP_vfixu8(f_out, 1, dec + pos * 4ull, 1, chunk * 4u);
        pos += chunk;
    }
}

// ---------------------------------------------------------------------------
// Per-Case State & Lifecycle
// ---------------------------------------------------------------------------

typedef struct cvs_state {
    cvs_kind kind;
    cvs_cand_id base_cand;
    uint64_t n;
    uint32_t bw;
    int corrupt;

    bm_gpu_codec *eng;

    // Metal shared buffers for ours (zero-copy unified memory)
    id<MTLBuffer> ours_in;
    id<MTLBuffer> ours_mid;
    id<MTLBuffer> ours_out;
    id<MTLBuffer> ours_off;
    id<MTLBuffer> ours_len;

    // Separate host buffers for base (no cross-side cache contamination)
    uint8_t *base_in;
    uint8_t *base_mid;
    uint8_t *base_out;
    uint64_t *base_off;
    uint32_t *base_len;

    // Preallocated Apple/GCD scratch (ZERO malloc/free inside timed loops!)
    uint8_t *sha_cv_a;
    uint8_t *sha_cv_b;
    uint8_t *lz4_enc_scratch[CVS_CPU_THREADS];
    uint8_t *lz4_dec_scratch[CVS_CPU_THREADS];
    float *vdsp_in[CVS_CPU_THREADS];
    float *vdsp_out[CVS_CPU_THREADS];

    bm_codec_lz4_desc lz4_desc;
    size_t lz4_comp_cap;

    // Outputs for verification
    uint32_t ours_crc;
    uint32_t base_crc;
    uint8_t ours_dig[32];
    uint8_t base_dig[32];
} cvs_state;

static void cvs_release(void *p)
{
    cvs_state *s = (cvs_state *)p;
    if (s == NULL) {
        return;
    }
    bm_gpu_codec_free(s->eng);
    s->ours_in = nil;
    s->ours_mid = nil;
    s->ours_out = nil;
    s->ours_off = nil;
    s->ours_len = nil;
    free(s->base_in);
    free(s->base_mid);
    free(s->base_out);
    free(s->base_off);
    free(s->base_len);
    free(s->sha_cv_a);
    free(s->sha_cv_b);
    for (uint32_t t = 0u; t < CVS_CPU_THREADS; t++) {
        free(s->lz4_enc_scratch[t]);
        free(s->lz4_dec_scratch[t]);
        free(s->vdsp_in[t]);
        free(s->vdsp_out[t]);
    }
    free(s);
}

static bm_status cvs_run_ours_once(cvs_state *s)
{
    switch (s->kind) {
    case CVS_HETERO_BLAKE3:
        return bm_gpu_codec_blake3(s->eng, (__bridge void *)s->ours_in,
                                   (size_t)s->n, s->ours_dig, NULL, NULL);
    case CVS_CPU_CRC32C:
        return bm_cpu_codec_crc32c(s->ours_in.contents, (size_t)s->n, 0u,
                                   &s->ours_crc, NULL);
    case CVS_HETERO_LZ4_ENC:
        return bm_gpu_codec_lz4_compress(
            s->eng, &s->lz4_desc, (__bridge void *)s->ours_in,
            (__bridge void *)s->ours_mid, (__bridge void *)s->ours_off,
            (__bridge void *)s->ours_len, NULL, NULL, NULL);
    case CVS_HETERO_LZ4_DEC:
        return bm_gpu_codec_lz4_decompress(
            s->eng, &s->lz4_desc, (__bridge void *)s->ours_mid, s->lz4_comp_cap,
            (__bridge void *)s->ours_off, (__bridge void *)s->ours_len,
            (__bridge void *)s->ours_out, NULL, NULL);
    case CVS_HETERO_BITPACK_U32: {
        bm_status st = bm_gpu_codec_bitpack_encode(
            s->eng, (__bridge void *)s->ours_in, s->n, s->bw,
            (__bridge void *)s->ours_mid, NULL, NULL);
        if (st != BM_OK) {
            return st;
        }
        return bm_gpu_codec_bitpack_decode(
            s->eng, (__bridge void *)s->ours_mid, s->n, s->bw,
            (__bridge void *)s->ours_out, NULL, NULL);
    }
    case CVS_HETERO_BSS_F32: {
        bm_status st = bm_gpu_codec_bss_encode(
            s->eng, (__bridge void *)s->ours_in, s->n, BM_CODEC_BSS_F32,
            (__bridge void *)s->ours_mid, NULL, NULL);
        if (st != BM_OK) {
            return st;
        }
        return bm_gpu_codec_bss_decode(
            s->eng, (__bridge void *)s->ours_mid, s->n, BM_CODEC_BSS_F32,
            (__bridge void *)s->ours_out, NULL, NULL);
    }
    }
    return BM_ERR_ARG;
}

static bm_status cvs_run_base_cand(cvs_state *s, cvs_cand_id cid)
{
    dispatch_queue_t gq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    switch (cid) {
    case CC_SHA256_MERKLE_10C:
        base_sha256_merkle_10c_pp(s->base_in, (size_t)s->n, s->sha_cv_a,
                                  s->sha_cv_b, s->base_dig);
        return BM_OK;
    case CC_SHA256_1T:
        base_sha256_1t(s->base_in, (size_t)s->n, s->base_dig);
        return BM_OK;
    case CC_CRC_S8_10C:
        s->base_crc = base_crc32c_gcd(s->base_in, (size_t)s->n, 1);
        return BM_OK;
    case CC_CRC_S4_10C:
        s->base_crc = base_crc32c_gcd(s->base_in, (size_t)s->n, 0);
        return BM_OK;
    case CC_CRC_S8_1T:
        s->base_crc = crc32c_s8_serial(s->base_in, (size_t)s->n);
        return BM_OK;
    case CC_LZ4_ENC_10C: {
        const uint32_t nc = s->lz4_desc.n_chunks;
        const uint64_t cs = s->lz4_desc.chunk_size;
        const uint64_t stride = s->lz4_desc.slot_stride;
        const uint64_t raw_b = s->lz4_desc.raw_bytes;
        dispatch_apply(CVS_CPU_THREADS, gq, ^(size_t t) {
            const uint32_t lo = (uint32_t)(((uint64_t)nc * t) / CVS_CPU_THREADS);
            const uint32_t hi =
                (uint32_t)(((uint64_t)nc * (t + 1u)) / CVS_CPU_THREADS);
            void *sc = s->lz4_enc_scratch[t];
            for (uint32_t c = lo; c < hi; c++) {
                const uint64_t ro = (uint64_t)c * cs;
                const size_t rl =
                    (raw_b - ro > cs) ? (size_t)cs : (size_t)(raw_b - ro);
                const uint64_t oo = (uint64_t)c * stride;
                const size_t cw = compression_encode_buffer(
                    s->base_mid + oo, (size_t)stride, s->base_in + ro, rl, sc,
                    COMPRESSION_LZ4_RAW);
                s->base_off[c] = oo;
                s->base_len[c] = (uint32_t)cw;
            }
        });
        return BM_OK;
    }
    case CC_LZ4_ENC_1T: {
        const uint32_t nc = s->lz4_desc.n_chunks;
        const uint64_t cs = s->lz4_desc.chunk_size;
        const uint64_t stride = s->lz4_desc.slot_stride;
        const uint64_t raw_b = s->lz4_desc.raw_bytes;
        void *sc = s->lz4_enc_scratch[0];
        for (uint32_t c = 0u; c < nc; c++) {
            const uint64_t ro = (uint64_t)c * cs;
            const size_t rl =
                (raw_b - ro > cs) ? (size_t)cs : (size_t)(raw_b - ro);
            const uint64_t oo = (uint64_t)c * stride;
            const size_t cw = compression_encode_buffer(
                s->base_mid + oo, (size_t)stride, s->base_in + ro, rl, sc,
                COMPRESSION_LZ4_RAW);
            s->base_off[c] = oo;
            s->base_len[c] = (uint32_t)cw;
        }
        return BM_OK;
    }
    case CC_LZ4_DEC_10C: {
        const uint32_t nc = s->lz4_desc.n_chunks;
        const uint64_t cs = s->lz4_desc.chunk_size;
        const uint64_t raw_b = s->lz4_desc.raw_bytes;
        dispatch_apply(CVS_CPU_THREADS, gq, ^(size_t t) {
            const uint32_t lo = (uint32_t)(((uint64_t)nc * t) / CVS_CPU_THREADS);
            const uint32_t hi =
                (uint32_t)(((uint64_t)nc * (t + 1u)) / CVS_CPU_THREADS);
            void *sc = s->lz4_dec_scratch[t];
            for (uint32_t c = lo; c < hi; c++) {
                const uint64_t ro = (uint64_t)c * cs;
                const size_t rl =
                    (raw_b - ro > cs) ? (size_t)cs : (size_t)(raw_b - ro);
                (void)compression_decode_buffer(
                    s->base_out + ro, rl, s->base_mid + s->base_off[c],
                    s->base_len[c], sc, COMPRESSION_LZ4_RAW);
            }
        });
        return BM_OK;
    }
    case CC_LZ4_DEC_1T: {
        const uint32_t nc = s->lz4_desc.n_chunks;
        const uint64_t cs = s->lz4_desc.chunk_size;
        const uint64_t raw_b = s->lz4_desc.raw_bytes;
        void *sc = s->lz4_dec_scratch[0];
        for (uint32_t c = 0u; c < nc; c++) {
            const uint64_t ro = (uint64_t)c * cs;
            const size_t rl =
                (raw_b - ro > cs) ? (size_t)cs : (size_t)(raw_b - ro);
            (void)compression_decode_buffer(
                s->base_out + ro, rl, s->base_mid + s->base_off[c],
                s->base_len[c], sc, COMPRESSION_LZ4_RAW);
        }
        return BM_OK;
    }
    case CC_BP_10C: {
        const uint64_t nb = (s->n - 1ull) / 128ull + 1ull;
        dispatch_apply(CVS_CPU_THREADS, gq, ^(size_t t) {
            const uint64_t lo = (nb * (uint64_t)t) / CVS_CPU_THREADS;
            const uint64_t hi = (nb * (uint64_t)(t + 1u)) / CVS_CPU_THREADS;
            base_bitpack_scalar_range((const uint32_t *)s->base_in, s->base_mid,
                                      (uint32_t *)s->base_out, s->n, s->bw, lo,
                                      hi);
        });
        return BM_OK;
    }
    case CC_BP_1T: {
        const uint64_t nb = (s->n - 1ull) / 128ull + 1ull;
        base_bitpack_scalar_range((const uint32_t *)s->base_in, s->base_mid,
                                  (uint32_t *)s->base_out, s->n, s->bw, 0ull,
                                  nb);
        return BM_OK;
    }
    case CC_VIMAGE_10C: {
        dispatch_apply(CVS_CPU_THREADS, gq, ^(size_t t) {
            const uint64_t lo =
                ((s->n * (uint64_t)t) / CVS_CPU_THREADS) & ~127ull;
            const uint64_t hi =
                (t + 1u == CVS_CPU_THREADS)
                    ? s->n
                    : (((s->n * (uint64_t)(t + 1u)) / CVS_CPU_THREADS) &
                       ~127ull);
            base_bss_vimage_strip(s->base_in, s->base_mid, s->base_out, s->n,
                                  lo, hi, kvImageDoNotTile);
        });
        return BM_OK;
    }
    case CC_VIMAGE_AUTO:
        base_bss_vimage_strip(s->base_in, s->base_mid, s->base_out, s->n, 0ull,
                              s->n, kvImageNoFlags);
        return BM_OK;
    case CC_VDSP_MTRANS_10C: {
        dispatch_apply(CVS_CPU_THREADS, gq, ^(size_t t) {
            const uint64_t lo =
                ((s->n * (uint64_t)t) / CVS_CPU_THREADS) & ~127ull;
            const uint64_t hi =
                (t + 1u == CVS_CPU_THREADS)
                    ? s->n
                    : (((s->n * (uint64_t)(t + 1u)) / CVS_CPU_THREADS) &
                       ~127ull);
            base_bss_vdsp_strip(s->base_in, s->base_mid, s->base_out,
                                s->vdsp_in[t], s->vdsp_out[t], s->n, lo, hi);
        });
        return BM_OK;
    }
    case CC_BSS_10C: {
        dispatch_apply(CVS_CPU_THREADS, gq, ^(size_t t) {
            const uint64_t lo =
                ((s->n * (uint64_t)t) / CVS_CPU_THREADS) & ~127ull;
            const uint64_t hi =
                (t + 1u == CVS_CPU_THREADS)
                    ? s->n
                    : (((s->n * (uint64_t)(t + 1u)) / CVS_CPU_THREADS) &
                       ~127ull);
            base_bss_scalar_range(s->base_in, s->base_mid, s->base_out, s->n,
                                  lo, hi);
        });
        return BM_OK;
    }
    case CC_BSS_1T:
        base_bss_scalar_range(s->base_in, s->base_mid, s->base_out, s->n, 0ull,
                              s->n);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status cvs_sample(void *state, int side, uint32_t calls, uint64_t *ns)
{
    cvs_state *s = (cvs_state *)state;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status st = (side == VS_OURS) ? cvs_run_ours_once(s)
                                         : cvs_run_base_cand(s, s->base_cand);
        if (st != BM_OK) {
            return st;
        }
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static int cvs_verify_side(cvs_state *s, int side, cvs_cand_id cid,
                           char *detail, size_t dsz)
{
    if (s->kind == CVS_HETERO_BLAKE3) {
        if (side == VS_OURS) {
            uint8_t ref[32];
            if (bm_cpu_codec_blake3(s->base_in, (size_t)s->n, ref, NULL) !=
                BM_OK) {
                snprintf(detail, dsz, "blake3_ref_fail");
                return 0;
            }
            if (s->corrupt == VS_OURS) {
                s->ours_dig[0] ^= 1u;
            }
            const int ok = (memcmp(s->ours_dig, ref, 32u) == 0);
            snprintf(detail, dsz, "exact=%s", ok ? "32B" : "MISMATCH");
            return ok;
        } else {
            uint8_t ref[32];
            if (cid == CC_SHA256_1T) {
                base_sha256_1t(s->base_in, (size_t)s->n, ref);
            } else {
                base_sha256_merkle_10c_pp(s->base_in, (size_t)s->n, s->sha_cv_a,
                                          s->sha_cv_b, ref);
            }
            if (s->corrupt == VS_BASE) {
                s->base_dig[0] ^= 1u;
            }
            const int ok = (memcmp(s->base_dig, ref, 32u) == 0);
            snprintf(detail, dsz, "exact=%s", ok ? "32B" : "MISMATCH");
            return ok;
        }
    }

    if (s->kind == CVS_CPU_CRC32C) {
        const uint32_t ref = crc32c_s8_serial(s->base_in, (size_t)s->n);
        if (side == VS_OURS) {
            if (s->corrupt == VS_OURS) {
                s->ours_crc ^= 1u;
            }
            const int ok = (s->ours_crc == ref);
            snprintf(detail, dsz, "crc=0x%08x", s->ours_crc);
            return ok;
        } else {
            if (s->corrupt == VS_BASE) {
                s->base_crc ^= 1u;
            }
            const int ok = (s->base_crc == ref);
            snprintf(detail, dsz, "crc=0x%08x", s->base_crc);
            return ok;
        }
    }

    if (s->kind == CVS_HETERO_LZ4_ENC) {
        const uint32_t nc = s->lz4_desc.n_chunks;
        const uint64_t cs = s->lz4_desc.chunk_size;
        const uint64_t raw_b = s->lz4_desc.raw_bytes;
        uint8_t *check_buf = (uint8_t *)malloc((size_t)raw_b);
        if (check_buf == NULL) {
            snprintf(detail, dsz, "oom");
            return 0;
        }
        uint64_t comp_sum = 0ull;
        int ok = 1;
        if (side == VS_OURS) {
            const uint8_t *comp = (const uint8_t *)s->ours_mid.contents;
            const uint64_t *offs = (const uint64_t *)s->ours_off.contents;
            const uint32_t *lens = (const uint32_t *)s->ours_len.contents;
            // Cross-decode EVERY chunk with Apple Compression.framework!
            for (uint32_t c = 0u; c < nc; c++) {
                const uint64_t ro = (uint64_t)c * cs;
                const size_t rl =
                    (raw_b - ro > cs) ? (size_t)cs : (size_t)(raw_b - ro);
                comp_sum += (uint64_t)lens[c];
                const size_t got = compression_decode_buffer(
                    check_buf + ro, rl, comp + offs[c], lens[c],
                    s->lz4_dec_scratch[0], COMPRESSION_LZ4_RAW);
                if (got != rl) {
                    ok = 0;
                    break;
                }
            }
            if (s->corrupt == VS_OURS) {
                check_buf[0] ^= 1u;
            }
            if (ok && memcmp(check_buf, s->base_in, (size_t)raw_b) != 0) {
                ok = 0;
            }
        } else {
            for (uint32_t c = 0u; c < nc; c++) {
                comp_sum += (uint64_t)s->base_len[c];
            }
            // Cross-decode Apple's LZ4_RAW output with our baremetal decoder!
            if (bm_cpu_codec_lz4_decompress(&s->lz4_desc, s->base_mid,
                                            s->lz4_comp_cap, s->base_off,
                                            s->base_len, check_buf,
                                            (size_t)raw_b, NULL) != BM_OK) {
                ok = 0;
            }
            if (s->corrupt == VS_BASE) {
                check_buf[0] ^= 1u;
            }
            if (ok && memcmp(check_buf, s->base_in, (size_t)raw_b) != 0) {
                ok = 0;
            }
        }
        free(check_buf);
        const double cr =
            comp_sum > 0ull ? (double)raw_b / (double)comp_sum : 0.0;
        snprintf(detail, dsz, "lossless=%s cr=%.2fx", ok ? "100%" : "FAIL", cr);
        return ok;
    }

    if (s->kind == CVS_HETERO_LZ4_DEC) {
        uint8_t *out = (side == VS_OURS) ? (uint8_t *)s->ours_out.contents
                                         : s->base_out;
        if (s->corrupt == side) {
            out[0] ^= 1u;
        }
        const int ok = (memcmp(out, s->base_in, (size_t)s->n) == 0);
        snprintf(detail, dsz, "exact=%s", ok ? "100%" : "MISMATCH");
        return ok;
    }

    if (s->kind == CVS_HETERO_BITPACK_U32) {
        uint32_t *out = (side == VS_OURS) ? (uint32_t *)s->ours_out.contents
                                          : (uint32_t *)s->base_out;
        if (s->corrupt == side) {
            out[0] ^= 1u;
        }
        const int ok = (memcmp(out, s->base_in, (size_t)s->n * 4u) == 0);
        snprintf(detail, dsz, "exact=%s bw=%u", ok ? "100%" : "MISMATCH",
                 s->bw);
        return ok;
    }

    if (s->kind == CVS_HETERO_BSS_F32) {
        uint8_t *mid = (side == VS_OURS) ? (uint8_t *)s->ours_mid.contents
                                         : s->base_mid;
        uint8_t *out = (side == VS_OURS) ? (uint8_t *)s->ours_out.contents
                                         : s->base_out;
        if (s->corrupt == side) {
            out[0] ^= 1u;
        }
        int ok = (memcmp(out, s->base_in, (size_t)s->n * 4u) == 0);
        // Also spot-check + full-verify intermediate encoded Parquet BSS layout
        // against the opposite side's encoded stream so neither skips encode.
        if (ok && memcmp(mid,
                         side == VS_OURS ? s->base_mid
                                         : (uint8_t *)s->ours_mid.contents,
                         (size_t)s->n * 4u) != 0) {
            ok = 0;
        }
        snprintf(detail, dsz, "exact=%s", ok ? "100%" : "MISMATCH");
        return ok;
    }

    return 0;
}

typedef struct cvs_cand_spec {
    cvs_cand_id id;
    const char *name;
} cvs_cand_spec;

static double trial_candidate(cvs_state *s, cvs_cand_id cid)
{
    uint64_t t_end = bm_cpu_now_ns() + CVS_TRIAL_WARM_NS;
    int warm = 0;
    while (warm < 1 || bm_cpu_now_ns() < t_end) {
        if (cvs_run_base_cand(s, cid) != BM_OK) {
            return INFINITY;
        }
        warm++;
        if (warm >= 8) {
            break;
        }
    }
    double samples[CVS_TRIAL_SAMPLES];
    for (int i = 0; i < CVS_TRIAL_SAMPLES; i++) {
        uint64_t t0 = bm_cpu_now_ns();
        if (cvs_run_base_cand(s, cid) != BM_OK) {
            return INFINITY;
        }
        samples[i] = (double)(bm_cpu_now_ns() - t0);
    }
    qsort(samples, CVS_TRIAL_SAMPLES, sizeof samples[0], cmp_double);
    return samples[CVS_TRIAL_SAMPLES / 2];
}

bm_status vs_codec_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size)
{
    @autoreleasepool {
        cvs_init_crc_tables();
        bm_status st = cvs_open_metal(message, message_size);
        if (st != BM_OK) {
            return st;
        }

        cvs_kind kind;
        uint64_t n = 0ull;
        uint32_t bw = 0u;
        if (strcmp(request->name, "codec.hetero.blake3") == 0) {
            kind = CVS_HETERO_BLAKE3;
            if (request->dim_count != 1 || request->dims[0] == 0ull) {
                snprintf(message, message_size, "need N bytes");
                return BM_ERR_ARG;
            }
            n = request->dims[0];
        } else if (strcmp(request->name, "cpu.codec.crc32c") == 0) {
            kind = CVS_CPU_CRC32C;
            if (request->dim_count != 1 || request->dims[0] == 0ull) {
                snprintf(message, message_size, "need N bytes");
                return BM_ERR_ARG;
            }
            n = request->dims[0];
        } else if (strcmp(request->name, "codec.hetero.lz4_enc") == 0) {
            kind = CVS_HETERO_LZ4_ENC;
            if (request->dim_count != 1 || request->dims[0] == 0ull) {
                snprintf(message, message_size, "need N bytes");
                return BM_ERR_ARG;
            }
            n = request->dims[0];
        } else if (strcmp(request->name, "codec.hetero.lz4_dec") == 0) {
            kind = CVS_HETERO_LZ4_DEC;
            if (request->dim_count != 1 || request->dims[0] == 0ull) {
                snprintf(message, message_size, "need N bytes");
                return BM_ERR_ARG;
            }
            n = request->dims[0];
        } else if (strcmp(request->name, "codec.hetero.bitpack.u32") == 0) {
            kind = CVS_HETERO_BITPACK_U32;
            if (request->dim_count != 2 || request->dims[0] == 0ull ||
                request->dims[1] < 1ull || request->dims[1] > 32ull) {
                snprintf(message, message_size, "need NxBW with BW in 1..32");
                return BM_ERR_ARG;
            }
            n = request->dims[0];
            bw = (uint32_t)request->dims[1];
        } else if (strcmp(request->name, "codec.hetero.bss.f32") == 0) {
            kind = CVS_HETERO_BSS_F32;
            if (request->dim_count != 1 || request->dims[0] == 0ull) {
                snprintf(message, message_size, "need N float32 elements");
                return BM_ERR_ARG;
            }
            n = request->dims[0];
        } else {
            snprintf(message, message_size, "unknown codec vs case: %s",
                     request->name);
            return BM_ERR_ARG;
        }

        cvs_state *s = (cvs_state *)calloc(1u, sizeof(cvs_state));
        if (s == NULL) {
            snprintf(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        s->kind = kind;
        s->n = n;
        s->bw = bw;
        s->corrupt = request->corrupt;

        const bm_codec_mode mode =
            (kind == CVS_CPU_CRC32C) ? BM_CODEC_CPU : BM_CODEC_HETERO;
        st = bm_gpu_codec_create((__bridge void *)g_cvs_dev,
                                 (__bridge void *)g_cvs_q, mode, &s->eng,
                                 message, message_size);
        if (st != BM_OK) {
            cvs_release(s);
            return st;
        }

        // Allocate inputs, outputs, and preallocated Apple/GCD scratch.
        if (kind == CVS_HETERO_BLAKE3 || kind == CVS_CPU_CRC32C) {
            s->ours_in = [g_cvs_dev
                newBufferWithLength:(size_t)n
                            options:MTLResourceStorageModeShared];
            s->base_in = (uint8_t *)malloc((size_t)n);
            if (s->ours_in == nil || s->base_in == NULL) {
                cvs_release(s);
                snprintf(message, message_size, "buffer allocation failed");
                return BM_ERR_MEMORY;
            }
            fill_realistic_corpus(s->base_in, (size_t)n, 0xC0DEC001ull + n);
            memcpy(s->ours_in.contents, s->base_in, (size_t)n);
            if (kind == CVS_HETERO_BLAKE3) {
                const size_t nc = ((size_t)n + 1023u) >> 10;
                const size_t cv_sz = (nc > 0u ? nc : 1u) * 32u;
                s->sha_cv_a = (uint8_t *)malloc(cv_sz);
                s->sha_cv_b = (uint8_t *)malloc(cv_sz);
                if (s->sha_cv_a == NULL || s->sha_cv_b == NULL) {
                    cvs_release(s);
                    snprintf(message, message_size, "sha scratch alloc failed");
                    return BM_ERR_MEMORY;
                }
            }
            pair->bytes = (double)n;
            pair->flops = 0.0;
        } else if (kind == CVS_HETERO_LZ4_ENC || kind == CVS_HETERO_LZ4_DEC) {
            st = bm_codec_lz4_desc_init(n, BM_CODEC_LZ4_DEFAULT_CHUNK_BYTES,
                                        &s->lz4_desc);
            if (st != BM_OK) {
                cvs_release(s);
                snprintf(message, message_size, "lz4 desc init failed");
                return st;
            }
            const size_t cap = (size_t)bm_codec_lz4_max_comp_bytes(&s->lz4_desc);
            s->lz4_comp_cap = cap;
            const size_t osz = (size_t)s->lz4_desc.n_chunks * sizeof(uint64_t);
            const size_t lsz = (size_t)s->lz4_desc.n_chunks * sizeof(uint32_t);
            s->ours_in = [g_cvs_dev
                newBufferWithLength:(size_t)n
                            options:MTLResourceStorageModeShared];
            s->ours_mid = [g_cvs_dev
                newBufferWithLength:cap
                            options:MTLResourceStorageModeShared];
            s->ours_out = [g_cvs_dev
                newBufferWithLength:(size_t)n
                            options:MTLResourceStorageModeShared];
            s->ours_off = [g_cvs_dev
                newBufferWithLength:osz
                            options:MTLResourceStorageModeShared];
            s->ours_len = [g_cvs_dev
                newBufferWithLength:lsz
                            options:MTLResourceStorageModeShared];
            s->base_in = (uint8_t *)malloc((size_t)n);
            s->base_mid = (uint8_t *)malloc(cap);
            s->base_out = (uint8_t *)malloc((size_t)n);
            s->base_off = (uint64_t *)malloc(osz);
            s->base_len = (uint32_t *)malloc(lsz);
            const size_t esc =
                compression_encode_scratch_buffer_size(COMPRESSION_LZ4_RAW);
            const size_t dsc =
                compression_decode_scratch_buffer_size(COMPRESSION_LZ4_RAW);
            for (uint32_t t = 0u; t < CVS_CPU_THREADS; t++) {
                s->lz4_enc_scratch[t] =
                    (uint8_t *)malloc(esc > 0u ? esc : 64u);
                s->lz4_dec_scratch[t] =
                    (uint8_t *)malloc(dsc > 0u ? dsc : 64u);
                if (s->lz4_enc_scratch[t] == NULL ||
                    s->lz4_dec_scratch[t] == NULL) {
                    cvs_release(s);
                    snprintf(message, message_size, "lz4 scratch alloc failed");
                    return BM_ERR_MEMORY;
                }
            }
            if (s->ours_in == nil || s->ours_mid == nil || s->ours_out == nil ||
                s->ours_off == nil || s->ours_len == nil ||
                s->base_in == NULL || s->base_mid == NULL ||
                s->base_out == NULL || s->base_off == NULL ||
                s->base_len == NULL) {
                cvs_release(s);
                snprintf(message, message_size, "lz4 buffer alloc failed");
                return BM_ERR_MEMORY;
            }
            fill_realistic_corpus(s->base_in, (size_t)n, 0x124C0DECull + n);
            memcpy(s->ours_in.contents, s->base_in, (size_t)n);
            if (kind == CVS_HETERO_LZ4_DEC) {
                // Compress once using Apple COMPRESSION_LZ4_RAW so both sides
                // decompress the exact same standard LZ4 raw byte stream!
                (void)cvs_run_base_cand(s, CC_LZ4_ENC_10C);
                memcpy(s->ours_mid.contents, s->base_mid, cap);
                memcpy(s->ours_off.contents, s->base_off, osz);
                memcpy(s->ours_len.contents, s->base_len, lsz);
            }
            pair->bytes = (double)n;
            pair->flops = 0.0;
        } else if (kind == CVS_HETERO_BITPACK_U32) {
            const size_t raw_b = (size_t)n * 4u;
            const size_t pk_b = (size_t)bm_codec_bitpack_bytes(n, bw);
            s->ours_in = [g_cvs_dev
                newBufferWithLength:raw_b
                            options:MTLResourceStorageModeShared];
            s->ours_mid = [g_cvs_dev
                newBufferWithLength:pk_b
                            options:MTLResourceStorageModeShared];
            s->ours_out = [g_cvs_dev
                newBufferWithLength:raw_b
                            options:MTLResourceStorageModeShared];
            s->base_in = (uint8_t *)malloc(raw_b);
            s->base_mid = (uint8_t *)malloc(pk_b);
            s->base_out = (uint8_t *)malloc(raw_b);
            if (s->ours_in == nil || s->ours_mid == nil || s->ours_out == nil ||
                s->base_in == NULL || s->base_mid == NULL ||
                s->base_out == NULL) {
                cvs_release(s);
                snprintf(message, message_size, "bitpack buffer alloc failed");
                return BM_ERR_MEMORY;
            }
            fill_realistic_u32((uint32_t *)s->base_in, n, bw,
                               0xB179A000ull + n + bw);
            memcpy(s->ours_in.contents, s->base_in, raw_b);
            pair->bytes = 2.0 * ((double)raw_b + (double)pk_b);
            pair->flops = 0.0;
        } else {
            // CVS_HETERO_BSS_F32
            const size_t raw_b = (size_t)n * 4u;
            s->ours_in = [g_cvs_dev
                newBufferWithLength:raw_b
                            options:MTLResourceStorageModeShared];
            s->ours_mid = [g_cvs_dev
                newBufferWithLength:raw_b
                            options:MTLResourceStorageModeShared];
            s->ours_out = [g_cvs_dev
                newBufferWithLength:raw_b
                            options:MTLResourceStorageModeShared];
            s->base_in = (uint8_t *)malloc(raw_b);
            s->base_mid = (uint8_t *)malloc(raw_b);
            s->base_out = (uint8_t *)malloc(raw_b);
            for (uint32_t t = 0u; t < CVS_CPU_THREADS; t++) {
                s->vdsp_in[t] =
                    (float *)malloc((size_t)CVS_VDSP_TILE * 4u * sizeof(float));
                s->vdsp_out[t] =
                    (float *)malloc((size_t)CVS_VDSP_TILE * 4u * sizeof(float));
                if (s->vdsp_in[t] == NULL || s->vdsp_out[t] == NULL) {
                    cvs_release(s);
                    snprintf(message, message_size, "vdsp scratch alloc failed");
                    return BM_ERR_MEMORY;
                }
            }
            if (s->ours_in == nil || s->ours_mid == nil || s->ours_out == nil ||
                s->base_in == NULL || s->base_mid == NULL ||
                s->base_out == NULL) {
                cvs_release(s);
                snprintf(message, message_size, "bss buffer alloc failed");
                return BM_ERR_MEMORY;
            }
            fill_realistic_f32((float *)s->base_in, n, 0xB55F3200ull + n);
            memcpy(s->ours_in.contents, s->base_in, raw_b);
            pair->bytes = 4.0 * (double)raw_b;
            pair->flops = 0.0;
        }

        // Trial all baseline candidates and pick the fastest (by shown_4g).
        cvs_cand_spec cands[CVS_MAX_CANDS];
        int ncands = 0;
        if (kind == CVS_HETERO_BLAKE3) {
            cands[ncands++] = (cvs_cand_spec){CC_SHA256_MERKLE_10C,
                                              "cc.sha256.m10"};
            cands[ncands++] = (cvs_cand_spec){CC_SHA256_1T, "cc.sha256.1t"};
        } else if (kind == CVS_CPU_CRC32C) {
            cands[ncands++] = (cvs_cand_spec){CC_CRC_S8_10C, "gcd.s8.10c"};
            cands[ncands++] = (cvs_cand_spec){CC_CRC_S4_10C, "gcd.s4.10c"};
            cands[ncands++] = (cvs_cand_spec){CC_CRC_S8_1T, "cpu.s8.1t"};
        } else if (kind == CVS_HETERO_LZ4_ENC) {
            cands[ncands++] = (cvs_cand_spec){CC_LZ4_ENC_10C, "apple.lz4.10c"};
            cands[ncands++] = (cvs_cand_spec){CC_LZ4_ENC_1T, "apple.lz4.1t"};
        } else if (kind == CVS_HETERO_LZ4_DEC) {
            cands[ncands++] = (cvs_cand_spec){CC_LZ4_DEC_10C, "apple.lz4d.10c"};
            cands[ncands++] = (cvs_cand_spec){CC_LZ4_DEC_1T, "apple.lz4d.1t"};
        } else if (kind == CVS_HETERO_BITPACK_U32) {
            cands[ncands++] = (cvs_cand_spec){CC_BP_10C, "gcd.bp.10c"};
            cands[ncands++] = (cvs_cand_spec){CC_BP_1T, "cpu.bp.1t"};
        } else {
            cands[ncands++] = (cvs_cand_spec){CC_VIMAGE_10C, "vimg.10c"};
            cands[ncands++] = (cvs_cand_spec){CC_VIMAGE_AUTO, "vimg.auto"};
            cands[ncands++] = (cvs_cand_spec){CC_VDSP_MTRANS_10C, "vdsp.10c"};
            cands[ncands++] = (cvs_cand_spec){CC_BSS_10C, "gcd.bss.10c"};
            cands[ncands++] = (cvs_cand_spec){CC_BSS_1T, "cpu.bss.1t"};
        }

        double best_shown = INFINITY;
        int best_idx = 0;
        size_t tpos = 0u;
        pair->trials[0] = '\0';
        for (int i = 0; i < ncands; i++) {
            const double med = trial_candidate(s, cands[i].id);
            const double sh = shown_4g(med);
            tpos += (size_t)snprintf(
                pair->trials + tpos,
                tpos < sizeof pair->trials ? sizeof pair->trials - tpos : 0u,
                "%s%s=%.4g", i > 0 ? " " : "", cands[i].name, med);
            if (sh < best_shown) {
                best_shown = sh;
                best_idx = i;
            }
        }
        s->base_cand = cands[best_idx].id;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 cands[best_idx].name);

        // Run both sides once (plus hetero calibration warm calls) and verify.
        for (int w = 0; w < 5; w++) {
            st = cvs_run_ours_once(s);
            if (st != BM_OK) {
                cvs_release(s);
                snprintf(message, message_size, "ours run failed: %s",
                         bm_status_str(st));
                return st;
            }
        }
        st = cvs_run_base_cand(s, s->base_cand);
        if (st != BM_OK) {
            cvs_release(s);
            snprintf(message, message_size, "base run failed: %s",
                     bm_status_str(st));
            return st;
        }

        pair->check_pass[VS_OURS] = cvs_verify_side(
            s, VS_OURS, s->base_cand, pair->check[VS_OURS],
            sizeof pair->check[VS_OURS]);
        pair->check_pass[VS_BASE] = cvs_verify_side(
            s, VS_BASE, s->base_cand, pair->check[VS_BASE],
            sizeof pair->check[VS_BASE]);

        pair->state = s;
        pair->sample = cvs_sample;
        pair->release = cvs_release;
        pair->calls = 1u;
        return BM_OK;
    }
}
