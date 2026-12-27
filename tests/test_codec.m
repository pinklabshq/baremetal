// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <compression.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/codec.h>

static int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static inline uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static uint32_t crc32c_ref_scalar(const uint8_t *data, size_t n, uint32_t init)
{
    uint32_t c = ~init;
    for (size_t i = 0u; i < n; i++) {
        c ^= data[i];
        for (int b = 0; b < 8; b++) {
            c = (c >> 1) ^ ((c & 1u) ? 0x82F63B78u : 0u);
        }
    }
    return ~c;
}

static void hex_to_bytes(const char *hex, uint8_t out[32])
{
    for (int i = 0; i < 32; i++) {
        unsigned hi = 0u, lo = 0u;
        char c0 = hex[i * 2];
        char c1 = hex[i * 2 + 1];
        hi = (c0 >= '0' && c0 <= '9')
                 ? (unsigned)(c0 - '0')
                 : (unsigned)((c0 >= 'a' ? c0 - 'a' : c0 - 'A') + 10);
        lo = (c1 >= '0' && c1 <= '9')
                 ? (unsigned)(c1 - '0')
                 : (unsigned)((c1 >= 'a' ? c1 - 'a' : c1 - 'A') + 10);
        out[i] = (uint8_t)((hi << 4) | lo);
    }
}

// Pure scalar recursive left-balanced official BLAKE3-256 reference.
static const uint32_t kRefB3Iv[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};
static const uint8_t kRefB3Perm[16] = {
    2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8,
};

static inline uint32_t ref_rotr(uint32_t x, uint32_t r)
{
    return (x >> r) | (x << (32u - r));
}

static void ref_b3_g(uint32_t s[16], int a, int b, int c, int d, uint32_t mx,
                     uint32_t my)
{
    s[a] = s[a] + s[b] + mx;
    s[d] = ref_rotr(s[d] ^ s[a], 16u);
    s[c] = s[c] + s[d];
    s[b] = ref_rotr(s[b] ^ s[c], 12u);
    s[a] = s[a] + s[b] + my;
    s[d] = ref_rotr(s[d] ^ s[a], 8u);
    s[c] = s[c] + s[d];
    s[b] = ref_rotr(s[b] ^ s[c], 7u);
}

static void ref_b3_compress(const uint32_t cv[8], const uint32_t m_in[16],
                            uint64_t ctr, uint32_t blen, uint32_t fl,
                            uint32_t out[8])
{
    uint32_t s[16];
    uint32_t m[16];
    memcpy(s, cv, 32u);
    memcpy(m, m_in, 64u);
    s[8] = kRefB3Iv[0];
    s[9] = kRefB3Iv[1];
    s[10] = kRefB3Iv[2];
    s[11] = kRefB3Iv[3];
    s[12] = (uint32_t)ctr;
    s[13] = (uint32_t)(ctr >> 32);
    s[14] = blen;
    s[15] = fl;
    for (int p = 0; p < 7; p++) {
        ref_b3_g(s, 0, 4, 8, 12, m[0], m[1]);
        ref_b3_g(s, 1, 5, 9, 13, m[2], m[3]);
        ref_b3_g(s, 2, 6, 10, 14, m[4], m[5]);
        ref_b3_g(s, 3, 7, 11, 15, m[6], m[7]);
        ref_b3_g(s, 0, 5, 10, 15, m[8], m[9]);
        ref_b3_g(s, 1, 6, 11, 12, m[10], m[11]);
        ref_b3_g(s, 2, 7, 8, 13, m[12], m[13]);
        ref_b3_g(s, 3, 4, 9, 14, m[14], m[15]);
        if (p < 6) {
            uint32_t nm[16];
            for (int i = 0; i < 16; i++) {
                nm[i] = m[kRefB3Perm[i]];
            }
            memcpy(m, nm, sizeof nm);
        }
    }
    for (int i = 0; i < 8; i++) {
        out[i] = s[i] ^ s[i + 8];
    }
}

static void ref_b3_subtree(const uint8_t *data, size_t total, uint64_t c_start,
                           uint64_t c_count, int is_root, uint32_t out_cv[8])
{
    if (c_count == 1ull) {
        uint32_t cv[8];
        memcpy(cv, kRefB3Iv, 32u);
        if (total == 0u) {
            uint32_t z[16] = {0};
            ref_b3_compress(cv, z, 0ull, 0u, 1u | 2u | (is_root ? 8u : 0u),
                            out_cv);
            return;
        }
        const size_t base = (size_t)c_start * 1024u;
        const size_t clen = (total - base > 1024u) ? 1024u : (total - base);
        const size_t nblk = (clen + 63u) / 64u;
        for (size_t b = 0u; b < nblk; b++) {
            uint32_t m[16] = {0};
            const size_t blen =
                (clen - b * 64u >= 64u) ? 64u : (clen - b * 64u);
            memcpy(m, data + base + b * 64u, blen);
            uint32_t fl = (b == 0u ? 1u : 0u) |
                          (b + 1u == nblk ? (2u | (is_root ? 8u : 0u)) : 0u);
            ref_b3_compress(cv, m, c_start, (uint32_t)blen, fl, cv);
        }
        memcpy(out_cv, cv, 32u);
        return;
    }
    // Largest power of 2 strictly less than c_count.
    uint64_t left = 1ull;
    while ((left << 1ull) < c_count) {
        left <<= 1ull;
    }
    uint32_t lcv[8], rcv[8], m[16];
    ref_b3_subtree(data, total, c_start, left, 0, lcv);
    ref_b3_subtree(data, total, c_start + left, c_count - left, 0, rcv);
    memcpy(m, lcv, 32u);
    memcpy(m + 8, rcv, 32u);
    ref_b3_compress(kRefB3Iv, m, 0ull, 64u, 4u | (is_root ? 8u : 0u), out_cv);
}

static void blake3_ref_scalar(const uint8_t *data, size_t n, uint8_t out[32])
{
    const uint64_t nc = (n == 0u) ? 1ull : (((uint64_t)n + 1023ull) >> 10);
    uint32_t cv[8];
    ref_b3_subtree(data, n, 0ull, nc, 1, cv);
    memcpy(out, cv, 32u);
}

static void fill_mixed_corpus(uint8_t *buf, size_t n, uint64_t seed)
{
    static const char kLog[] =
        "{\"ts\":1734201600,\"host\":\"m4pro-01\",\"svc\":\"ingest\","
        "\"latency_us\":142,\"status\":200,\"bytes\":65536,\"ok\":true}\n";
    const size_t klen = sizeof(kLog) - 1u;
    uint64_t st = seed;
    size_t i = 0u;
    while (i < n) {
        const uint32_t mode = (uint32_t)((i >> 12) % 4u);
        const size_t seg = (n - i < 4096u) ? (n - i) : 4096u;
        if (mode == 0u) {
            // Structured JSON-like logs with varying IDs/timestamps.
            for (size_t j = 0u; j < seg; j++) {
                uint8_t c = (uint8_t)kLog[j % klen];
                if (c >= '0' && c <= '9' && ((j & 7u) == 0u)) {
                    c = (uint8_t)('0' + (splitmix64(&st) % 10u));
                }
                buf[i + j] = c;
            }
        } else if (mode == 1u) {
            // Columnar telemetry with repeated runs + periodic jitter.
            for (size_t j = 0u; j < seg; j++) {
                if ((j & 63u) < 20u) {
                    buf[i + j] = (uint8_t)(0x40u + ((i >> 12) & 0x1Fu));
                } else {
                    buf[i + j] = (uint8_t)((j * 7u) ^ (uint8_t)(st & 0x0Fu));
                    if ((j & 15u) == 0u) {
                        (void)splitmix64(&st);
                    }
                }
            }
        } else if (mode == 2u) {
            // High-entropy pseudo-random incompressible block.
            for (size_t j = 0u; j < seg; j++) {
                buf[i + j] = (uint8_t)splitmix64(&st);
            }
        } else {
            // 4-byte aligned structured floats/integers.
            for (size_t j = 0u; j < seg; j += 4u) {
                uint32_t v = 0x3F800000u + (uint32_t)((j >> 2) & 0x3FFu) * 16u +
                             (uint32_t)(splitmix64(&st) & 0x7Fu);
                const size_t rem = (seg - j >= 4u) ? 4u : (seg - j);
                memcpy(buf + i + j, &v, rem);
            }
        }
        i += seg;
    }
}

// ---------------------------------------------------------------------------
// Non-HW CPU Tests
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    bm_codec_params bad_t = {BM_CODEC_MAX_THREADS + 1u, 0u};
    bm_codec_params bad_f = {1u, 1u};
    CHECK(bm_codec_params_check(NULL) == BM_OK);
    CHECK(bm_codec_params_check(&bad_t) == BM_ERR_RANGE);
    CHECK(bm_codec_params_check(&bad_f) == BM_ERR_ARG);

    bm_codec_lz4_desc d;
    CHECK(bm_codec_lz4_desc_init(1000u, 0u, NULL) == BM_ERR_ARG);
    CHECK(bm_codec_lz4_desc_init(1000u, 1024u, &d) == BM_ERR_ARG);
    CHECK(bm_codec_lz4_desc_init(1000u, 524288u, &d) == BM_ERR_ARG);
    CHECK(bm_codec_lz4_desc_init(0u, 65536u, &d) == BM_OK);
    CHECK(d.n_chunks == 0u);
    CHECK(bm_codec_lz4_desc_init(65537u, 65536u, &d) == BM_OK);
    CHECK(d.n_chunks == 2u);
    CHECK(bm_codec_lz4_desc_check(&d) == BM_OK);
    d.n_chunks = 3u;
    CHECK(bm_codec_lz4_desc_check(&d) == BM_ERR_ARG);

    uint32_t crc = 0u;
    uint8_t dig[32];
    CHECK(bm_cpu_codec_crc32c(NULL, 10u, 0u, &crc, NULL) == BM_ERR_ARG);
    CHECK(bm_cpu_codec_crc32c(&crc, 4u, 0u, NULL, NULL) == BM_ERR_ARG);
    CHECK(bm_cpu_codec_blake3(NULL, 10u, dig, NULL) == BM_ERR_ARG);
    CHECK(bm_cpu_codec_blake3(dig, 10u, NULL, NULL) == BM_ERR_ARG);

    uint32_t tmp[256] = {0};
    CHECK(bm_cpu_codec_bitpack_encode(tmp, 128u, 0u, tmp, 512u, NULL) ==
          BM_ERR_ARG);
    CHECK(bm_cpu_codec_bitpack_encode(tmp, 128u, 33u, tmp, 512u, NULL) ==
          BM_ERR_ARG);
    // Overlap rejection
    CHECK(bm_cpu_codec_bitpack_encode(tmp, 128u, 8u, tmp, 512u, NULL) ==
          BM_ERR_ARG);
    CHECK(bm_cpu_codec_bss_encode(tmp, 128u, BM_CODEC_BSS_F32, tmp, NULL) ==
          BM_ERR_ARG);
    CHECK(bm_cpu_codec_bss_encode(tmp, 128u, (bm_codec_bss_dtype)99, tmp + 128,
                                  NULL) == BM_ERR_ARG);
}

static void test_cpu_crc32c(void)
{
    uint32_t c = 0u;
    // RFC 3720 official Castagnoli CRC32C vectors.
    CHECK(bm_cpu_codec_crc32c(NULL, 0u, 0u, &c, NULL) == BM_OK && c == 0u);
    CHECK(bm_cpu_codec_crc32c(NULL, 0u, 0x12345678u, &c, NULL) == BM_OK &&
          c == 0x12345678u);
    const char *v123 = "123456789";
    CHECK(bm_cpu_codec_crc32c(v123, 9u, 0u, &c, NULL) == BM_OK &&
          c == 0xE3069283u);

    uint8_t z32[32];
    memset(z32, 0x00, 32u);
    CHECK(bm_cpu_codec_crc32c(z32, 32u, 0u, &c, NULL) == BM_OK &&
          c == 0x8A9136AAu);

    uint8_t ff32[32];
    memset(ff32, 0xFF, 32u);
    CHECK(bm_cpu_codec_crc32c(ff32, 32u, 0u, &c, NULL) == BM_OK &&
          c == 0x62A8AB43u);

    uint8_t asc[32], desc_b[32];
    for (int i = 0; i < 32; i++) {
        asc[i] = (uint8_t)i;
        desc_b[i] = (uint8_t)(31 - i);
    }
    CHECK(bm_cpu_codec_crc32c(asc, 32u, 0u, &c, NULL) == BM_OK &&
          c == 0x46DD794Eu);
    CHECK(bm_cpu_codec_crc32c(desc_b, 32u, 0u, &c, NULL) == BM_OK &&
          c == 0x113FDB5Cu);

    // RFC 3720 48-byte iSCSI Read(10) CDB vector.
    static const uint8_t kIscsi48[48] = {
        0x01, 0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00,
        0x00, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00, 0x18, 0x28, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    };
    CHECK(bm_cpu_codec_crc32c(kIscsi48, 48u, 0u, &c, NULL) == BM_OK &&
          c == 0xD9963A56u);

    // Unaligned offsets, odd lengths up to 200 KiB, chaining & GF(2) combine.
    const size_t max_n = 200017u;
    uint8_t *buf = (uint8_t *)malloc(max_n + 16u);
    CHECK(buf != NULL);
    fill_mixed_corpus(buf, max_n + 16u, 0xC3C32C01ull);
    static const size_t kLens[] = {
        0, 1, 2, 3, 7, 8, 9, 15, 31, 63, 64, 127, 4095, 4096, 16383, 16384,
        16385, 65535, 65536, 65537, 131073, 200003};
    bm_codec_params p1 = {1u, 0u};
    bm_codec_params p10 = {10u, 0u};
    for (size_t k = 0u; k < sizeof kLens / sizeof kLens[0]; k++) {
        const size_t n = kLens[k];
        const size_t unalign = k % 7u;
        const uint8_t *ptr = buf + unalign;
        const uint32_t init = (k & 1u) ? 0xA55A1234u : 0u;
        const uint32_t ref = crc32c_ref_scalar(ptr, n, init);
        uint32_t c1 = 0u, c10 = 0u;
        CHECK(bm_cpu_codec_crc32c(ptr, n, init, &c1, &p1) == BM_OK);
        CHECK(bm_cpu_codec_crc32c(ptr, n, init, &c10, &p10) == BM_OK);
        CHECK(c1 == ref);
        CHECK(c10 == ref);
        if (n > 1u) {
            const size_t mid = (n * 3u) / 7u;
            uint32_t ca = 0u, cb = 0u;
            CHECK(bm_cpu_codec_crc32c(ptr, mid, init, &ca, &p1) == BM_OK);
            CHECK(bm_cpu_codec_crc32c(ptr + mid, n - mid, 0u, &cb, &p10) ==
                  BM_OK);
            CHECK(bm_codec_crc32c_combine(ca, cb, (uint64_t)(n - mid)) == ref);
            uint32_t chained = 0u;
            CHECK(bm_cpu_codec_crc32c(ptr + mid, n - mid, ca, &chained, &p10) ==
                  BM_OK);
            CHECK(chained == ref);
        }
    }
    free(buf);
}

static void test_cpu_blake3(void)
{
    static const struct {
        size_t len;
        const char *hex;
    } kKat[] = {
        {0,
         "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"},
        {1,
         "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213"},
        {63,
         "e9bc37a594daad83be9470df7f7b3798297c3d834ce80ba85d6e207627b7db7b"},
        {64,
         "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98"},
        {65,
         "de1e5fa0be70df6d2be8fffd0e99ceaa8eb6e8c93a63f2d8d1c30ecb6b263dee"},
        {1024,
         "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7"},
        {1025,
         "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"},
        {2048,
         "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a"},
        {65536,
         "68d647e619a930e7b1082f74f334b0c65a315725569bdc123f0ee11881717bfe"},
        {102400,
         "bc3e3d41a1146b069abffad3c0d44860cf664390afce4d9661f7902e7943e085"},
    };
    const size_t max_kat = 350000u;
    uint8_t *inp = (uint8_t *)malloc(max_kat);
    CHECK(inp != NULL);
    for (size_t i = 0u; i < max_kat; i++) {
        inp[i] = (uint8_t)(i % 251u);
    }

    bm_codec_params p1 = {1u, 0u};
    bm_codec_params p10 = {10u, 0u};
    for (size_t k = 0u; k < sizeof kKat / sizeof kKat[0]; k++) {
        uint8_t want[32], d1[32], d10[32];
        hex_to_bytes(kKat[k].hex, want);
        CHECK(bm_cpu_codec_blake3(inp, kKat[k].len, d1, &p1) == BM_OK);
        CHECK(bm_cpu_codec_blake3(inp, kKat[k].len, d10, &p10) == BM_OK);
        CHECK(memcmp(d1, want, 32u) == 0);
        CHECK(memcmp(d10, want, 32u) == 0);
    }

    // Odd chunk counts exercising every carry-up Merkle tree shape.
    static const uint64_t kChunks[] = {
        3, 5, 6, 7, 63, 64, 65, 67, 97, 127, 128, 129, 131, 193, 255, 256, 257,
        321};
    for (size_t k = 0u; k < sizeof kChunks / sizeof kChunks[0]; k++) {
        const size_t n = (size_t)(kChunks[k] * 1024ull - (k % 17u) * 37u);
        uint8_t ref[32], d10[32];
        blake3_ref_scalar(inp, n, ref);
        CHECK(bm_cpu_codec_blake3(inp, n, d10, &p10) == BM_OK);
        CHECK(memcmp(d10, ref, 32u) == 0);
    }
    free(inp);
}

static void test_cpu_lz4_interop_and_fuzz(void)
{
    static const struct {
        size_t raw_bytes;
        uint32_t chunk_size;
    } kCases[] = {
        {0u, 65536u},      {1u, 4096u},       {12u, 4096u},
        {13u, 4096u},      {3000u, 4096u},    {4095u, 4096u},
        {4096u, 4096u},    {4097u, 4096u},    {10000u, 4097u},
        {65536u, 65536u},  {65537u, 65536u},  {300003u, 65536u},
        {300003u, 131072u},{400000u, 262144u},
    };

    const size_t enc_sc_sz =
        compression_encode_scratch_buffer_size(COMPRESSION_LZ4_RAW);
    const size_t dec_sc_sz =
        compression_decode_scratch_buffer_size(COMPRESSION_LZ4_RAW);
    void *enc_sc = enc_sc_sz > 0u ? malloc(enc_sc_sz) : NULL;
    void *dec_sc = dec_sc_sz > 0u ? malloc(dec_sc_sz) : NULL;

    for (size_t c = 0u; c < sizeof kCases / sizeof kCases[0]; c++) {
        const size_t n = kCases[c].raw_bytes;
        bm_codec_lz4_desc desc;
        CHECK(bm_codec_lz4_desc_init(n, kCases[c].chunk_size, &desc) == BM_OK);
        const size_t comp_cap = (size_t)bm_codec_lz4_max_comp_bytes(&desc);
        uint8_t *raw = (uint8_t *)malloc(n + 16u);
        uint8_t *comp = (uint8_t *)malloc(comp_cap + 16u);
        uint8_t *out = (uint8_t *)malloc(n + 16u);
        uint64_t *offs =
            (uint64_t *)malloc((size_t)(desc.n_chunks + 1u) * sizeof(uint64_t));
        uint32_t *lens =
            (uint32_t *)malloc((size_t)(desc.n_chunks + 1u) * sizeof(uint32_t));
        fill_mixed_corpus(raw, n, 0x124C9000ull + c);
        memset(out, 0xA5, n + 16u);

        uint64_t tot = 0ull;
        CHECK(bm_cpu_codec_lz4_compress(&desc, raw, comp, comp_cap, offs, lens,
                                        &tot, NULL) == BM_OK);
        CHECK(bm_cpu_codec_lz4_decompress(&desc, comp, comp_cap, offs, lens,
                                          out, n, NULL) == BM_OK);
        if (n > 0u) {
            CHECK(memcmp(raw, out, n) == 0);
        }
        // Check canary past out[n] untouched.
        for (size_t g = 0u; g < 16u; g++) {
            CHECK(out[n + g] == 0xA5);
        }

        // Cross-decode EVERY chunk with Apple Compression.framework LZ4_RAW!
        for (uint32_t ci = 0u; ci < desc.n_chunks; ci++) {
            const size_t raw_off = (size_t)ci * desc.chunk_size;
            const size_t raw_len = (n - raw_off > desc.chunk_size)
                                       ? desc.chunk_size
                                       : (n - raw_off);
            uint8_t *apple_dec = (uint8_t *)malloc(raw_len + 16u);
            const size_t got = compression_decode_buffer(
                apple_dec, raw_len, comp + offs[ci], lens[ci], dec_sc,
                COMPRESSION_LZ4_RAW);
            CHECK(got == raw_len);
            if (got == raw_len) {
                CHECK(memcmp(apple_dec, raw + raw_off, raw_len) == 0);
            }
            free(apple_dec);
        }

        // Reverse interop: compress EVERY chunk with Apple COMPRESSION_LZ4_RAW
        // into a tightly-packed buffer and decode with bm_cpu_codec_lz4_decompress!
        if (n > 0u) {
            uint8_t *packed = (uint8_t *)malloc(comp_cap + 16u);
            uint64_t cur = 0ull;
            for (uint32_t ci = 0u; ci < desc.n_chunks; ci++) {
                const size_t raw_off = (size_t)ci * desc.chunk_size;
                const size_t raw_len = (n - raw_off > desc.chunk_size)
                                           ? desc.chunk_size
                                           : (n - raw_off);
                const size_t cw = compression_encode_buffer(
                    packed + cur, comp_cap - (size_t)cur, raw + raw_off,
                    raw_len, enc_sc, COMPRESSION_LZ4_RAW);
                CHECK(cw > 0u);
                offs[ci] = cur;
                lens[ci] = (uint32_t)cw;
                cur += (uint64_t)cw;
            }
            memset(out, 0x5A, n);
            CHECK(bm_cpu_codec_lz4_decompress(&desc, packed, (size_t)cur, offs,
                                              lens, out, n, NULL) == BM_OK);
            CHECK(memcmp(raw, out, n) == 0);
            free(packed);
        }

        free(raw);
        free(comp);
        free(out);
        free(offs);
        free(lens);
    }

    // Hostile / corrupt LZ4 bounds fuzzing (ASan + UBSan proof).
    bm_codec_lz4_desc hdesc;
    CHECK(bm_codec_lz4_desc_init(4096u, 4096u, &hdesc) == BM_OK);
    uint8_t dst_fuzz[4096];
    uint64_t h_off = 0ull;

    // 1. Empty compressed chunk for non-empty raw
    {
        uint8_t b[1] = {0};
        uint32_t cl = 0u;
        CHECK(bm_cpu_codec_lz4_decompress(&hdesc, b, 1u, &h_off, &cl, dst_fuzz,
                                          4096u, NULL) == BM_ERR_ARG);
    }
    // 2. Truncated literal length (0xF0 followed by 0xFF EOF)
    {
        uint8_t b[3] = {0xF0, 0xFF, 0xFF};
        uint32_t cl = 3u;
        CHECK(bm_cpu_codec_lz4_decompress(&hdesc, b, 3u, &h_off, &cl, dst_fuzz,
                                          4096u, NULL) == BM_ERR_ARG);
    }
    // 3. Zero match offset
    {
        uint8_t b[7] = {0x40, 'A', 'B', 'C', 'D', 0x00, 0x00};
        uint32_t cl = 7u;
        CHECK(bm_cpu_codec_lz4_decompress(&hdesc, b, 7u, &h_off, &cl, dst_fuzz,
                                          4096u, NULL) == BM_ERR_ARG);
    }
    // 4. Out-of-bounds match offset (> written)
    {
        uint8_t b[7] = {0x40, 'A', 'B', 'C', 'D', 0x05, 0x00};
        uint32_t cl = 7u;
        CHECK(bm_cpu_codec_lz4_decompress(&hdesc, b, 7u, &h_off, &cl, dst_fuzz,
                                          4096u, NULL) == BM_ERR_ARG);
    }
    // 5. Output overflow via huge literal length (many 0xFFs)
    {
        uint8_t b[32];
        b[0] = 0xF0;
        memset(b + 1, 0xFF, 31u);
        uint32_t cl = 32u;
        CHECK(bm_cpu_codec_lz4_decompress(&hdesc, b, 32u, &h_off, &cl, dst_fuzz,
                                          4096u, NULL) == BM_ERR_ARG);
    }
    // 6. Output overflow via huge match length
    {
        uint8_t b[32];
        b[0] = 0x1F;
        b[1] = 'X';
        b[2] = 0x01;
        b[3] = 0x00;
        memset(b + 4, 0xFF, 28u);
        uint32_t cl = 32u;
        CHECK(bm_cpu_codec_lz4_decompress(&hdesc, b, 32u, &h_off, &cl, dst_fuzz,
                                          4096u, NULL) == BM_ERR_ARG);
    }
    // 7. Out-of-bounds chunk_offsets / chunk_comp_bytes
    {
        uint8_t b[16] = {0};
        uint64_t bad_off = 100ull;
        uint32_t cl = 4u;
        CHECK(bm_cpu_codec_lz4_decompress(&hdesc, b, 16u, &bad_off, &cl,
                                          dst_fuzz, 4096u, NULL) == BM_ERR_ARG);
    }
    // 8. 2000 deterministic mutated hostile streams -> zero crashes/UB.
    uint64_t fseed = 0xF022124ull;
    uint8_t valid_raw[4096];
    uint8_t valid_comp[4224];
    fill_mixed_corpus(valid_raw, 4096u, 0x5555ull);
    uint64_t vo = 0ull;
    uint32_t vl = 0u;
    CHECK(bm_cpu_codec_lz4_compress(&hdesc, valid_raw, valid_comp,
                                    sizeof valid_comp, &vo, &vl, NULL,
                                    NULL) == BM_OK);
    uint8_t mut[4224];
    for (int iter = 0; iter < 2000; iter++) {
        uint32_t cl = 1u + (uint32_t)(splitmix64(&fseed) % (vl + 1u));
        if (iter < 1000) {
            memcpy(mut, valid_comp, cl);
            for (int f = 0; f < 3; f++) {
                mut[splitmix64(&fseed) % cl] ^=
                    (uint8_t)(1u + (splitmix64(&fseed) % 255u));
            }
        } else {
            for (uint32_t j = 0u; j < cl; j++) {
                mut[j] = (uint8_t)splitmix64(&fseed);
            }
        }
        bm_status st = bm_cpu_codec_lz4_decompress(&hdesc, mut, cl, &h_off, &cl,
                                                   dst_fuzz, 4096u, NULL);
        CHECK(st == BM_OK || st == BM_ERR_ARG);
    }

    free(enc_sc);
    free(dec_sc);
}

static void test_cpu_columnar(void)
{
    uint64_t rng = 0xB179AC01ull;
    static const uint64_t kBpSizes[] = {0,   1,   3,   7,   15,   16,  17,
                                        127, 128, 129, 255, 256, 257, 16385};
    // 1. All 32 bit widths x odd sizes with 0xA5 guard canaries.
    for (uint32_t bw = 1u; bw <= 32u; bw++) {
        const uint32_t mask = (bw == 32u) ? 0xFFFFFFFFu : ((1u << bw) - 1u);
        for (size_t s = 0u; s < sizeof kBpSizes / sizeof kBpSizes[0]; s++) {
            const uint64_t n = kBpSizes[s];
            const size_t pb = (size_t)bm_codec_bitpack_bytes(n, bw);
            uint32_t *src = (uint32_t *)malloc((size_t)(n + 4u) * 4u);
            uint8_t *packed = (uint8_t *)malloc(pb + 32u);
            uint32_t *out = (uint32_t *)malloc((size_t)(n + 4u) * 4u);
            for (uint64_t i = 0ull; i < n; i++) {
                src[i] = (uint32_t)splitmix64(&rng);
            }
            memset(packed, 0xA5, pb + 32u);
            memset(out, 0xA5, (size_t)(n + 4u) * 4u);

            CHECK(bm_cpu_codec_bitpack_encode(src, n, bw, packed, pb, NULL) ==
                  BM_OK);
            for (size_t g = 0u; g < 32u; g++) {
                CHECK(packed[pb + g] == 0xA5);
            }
            CHECK(bm_cpu_codec_bitpack_decode(packed, pb, n, bw, out, NULL) ==
                  BM_OK);
            for (uint64_t i = 0ull; i < n; i++) {
                CHECK(out[i] == (src[i] & mask));
            }
            const uint8_t *tail_bytes = (const uint8_t *)(out + n);
            for (size_t g = 0u; g < 16u; g++) {
                CHECK(tail_bytes[g] == 0xA5);
            }
            free(src);
            free(packed);
            free(out);
        }
    }

    // 2. Delta-FOR across constant, monotonic, wrap-around, random, & hostile.
    for (int pattern = 0; pattern < 4; pattern++) {
        static const uint64_t kDfSizes[] = {0, 1, 2, 127, 128, 129, 16385};
        for (size_t s = 0u; s < sizeof kDfSizes / sizeof kDfSizes[0]; s++) {
            const uint64_t n = kDfSizes[s];
            const uint64_t nb = bm_codec_delta_for_blocks(n);
            const size_t max_p = (size_t)bm_codec_delta_for_max_payload_bytes(n);
            uint32_t *src = (uint32_t *)malloc((size_t)(n + 4u) * 4u);
            uint32_t *out = (uint32_t *)malloc((size_t)(n + 4u) * 4u);
            bm_codec_dfor_block *blks = (bm_codec_dfor_block *)malloc(
                (size_t)(nb + 1u) * sizeof(bm_codec_dfor_block));
            uint8_t *pay = (uint8_t *)malloc(max_p + 16u);
            uint32_t cur = (pattern == 2) ? 0xFFFFFFE0u : 100000u;
            for (uint64_t i = 0ull; i < n; i++) {
                if (pattern == 0) {
                    src[i] = cur;
                    cur += 7u; // constant delta -> bw == 0
                } else if (pattern == 1) {
                    src[i] = cur;
                    cur += 100u + (uint32_t)(splitmix64(&rng) & 0x3Fu);
                } else if (pattern == 2) {
                    src[i] = cur;
                    cur += 13u + (uint32_t)(splitmix64(&rng) & 0x1Fu); // wraps
                } else {
                    src[i] = (uint32_t)splitmix64(&rng);
                }
            }
            uint64_t pay_b = 0ull;
            CHECK(bm_cpu_codec_delta_for_encode(src, n, blks, pay, max_p,
                                                &pay_b, NULL) == BM_OK);
            if (pattern == 0) {
                CHECK(pay_b == 0ull);
            }
            memset(out, 0xA5, (size_t)(n + 4u) * 4u);
            CHECK(bm_cpu_codec_delta_for_decode(blks, pay, (size_t)pay_b, n,
                                                out, NULL) == BM_OK);
            if (n > 0ull) {
                CHECK(memcmp(src, out, (size_t)n * 4u) == 0);
            }
            if (n >= 128ull) {
                // Corrupt metadata checks
                bm_codec_dfor_block saved = blks[0];
                blks[0].bit_width = 33u;
                CHECK(bm_cpu_codec_delta_for_decode(blks, pay, (size_t)pay_b, n,
                                                    out, NULL) == BM_ERR_ARG);
                blks[0] = saved;
                blks[0].elem_count = 127u;
                CHECK(bm_cpu_codec_delta_for_decode(blks, pay, (size_t)pay_b, n,
                                                    out, NULL) == BM_ERR_ARG);
                blks[0] = saved;
                blks[0].bit_width = 8u;
                blks[0].byte_offset = pay_b + 16ull;
                CHECK(bm_cpu_codec_delta_for_decode(blks, pay, (size_t)pay_b, n,
                                                    out, NULL) == BM_ERR_ARG);
            }
            free(src);
            free(out);
            free(blks);
            free(pay);
        }
    }

    // 3. Parquet BYTE_STREAM_SPLIT (FP32 and FP64) on odd sizes.
    static const uint64_t kBssSizes[] = {0,  1,   3,   7,   15,    16,   17,
                                         63, 64, 65, 127, 128,   129, 4099,
                                         65539};
    for (int dt_i = 0; dt_i < 2; dt_i++) {
        const bm_codec_bss_dtype dt =
            dt_i == 0 ? BM_CODEC_BSS_F32 : BM_CODEC_BSS_F64;
        const size_t eb = dt_i == 0 ? 4u : 8u;
        for (size_t s = 0u; s < sizeof kBssSizes / sizeof kBssSizes[0]; s++) {
            const uint64_t n = kBssSizes[s];
            const size_t nb = (size_t)n * eb;
            uint8_t *src = (uint8_t *)malloc(nb + 16u);
            uint8_t *enc = (uint8_t *)malloc(nb + 16u);
            uint8_t *ref = (uint8_t *)malloc(nb + 16u);
            uint8_t *dec = (uint8_t *)malloc(nb + 16u);
            fill_mixed_corpus(src, nb, 0xB5500000ull + s + (uint64_t)dt_i * 99u);
            for (uint64_t i = 0ull; i < n; i++) {
                for (size_t k = 0u; k < eb; k++) {
                    ref[k * n + i] = src[i * eb + k];
                }
            }
            memset(enc, 0xA5, nb + 16u);
            memset(dec, 0xA5, nb + 16u);
            CHECK(bm_cpu_codec_bss_encode(src, n, dt, enc, NULL) == BM_OK);
            if (nb > 0u) {
                CHECK(memcmp(enc, ref, nb) == 0);
            }
            for (size_t g = 0u; g < 16u; g++) {
                CHECK(enc[nb + g] == 0xA5);
            }
            CHECK(bm_cpu_codec_bss_decode(enc, n, dt, dec, NULL) == BM_OK);
            if (nb > 0u) {
                CHECK(memcmp(dec, src, nb) == 0);
            }
            for (size_t g = 0u; g < 16u; g++) {
                CHECK(dec[nb + g] == 0xA5);
            }
            free(src);
            free(enc);
            free(ref);
            free(dec);
        }
    }
}

typedef struct cpu_tsan_arg {
    int tid;
    const uint8_t *raw;
    size_t n_bytes;
    uint32_t want_crc;
    uint8_t want_b3[32];
    int failed;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *p)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)p;
    bm_codec_lz4_desc desc;
    bm_codec_lz4_desc_init(a->n_bytes, 16384u, &desc);
    const size_t cap = (size_t)bm_codec_lz4_max_comp_bytes(&desc);
    uint8_t *comp = (uint8_t *)malloc(cap);
    uint8_t *dec = (uint8_t *)malloc(a->n_bytes);
    uint64_t *offs = (uint64_t *)malloc((size_t)desc.n_chunks * 8u);
    uint32_t *lens = (uint32_t *)malloc((size_t)desc.n_chunks * 4u);
    uint32_t *u32_out = (uint32_t *)malloc(a->n_bytes);
    const uint64_t n_u32 = a->n_bytes / 4u;
    const size_t bp_sz = (size_t)bm_codec_bitpack_bytes(n_u32, 11u);
    uint8_t *bp = (uint8_t *)malloc(bp_sz);
    for (int r = 0; r < 6; r++) {
        uint32_t c = 0u;
        uint8_t d[32];
        if (bm_cpu_codec_crc32c(a->raw, a->n_bytes, 0u, &c, NULL) != BM_OK ||
            c != a->want_crc) {
            a->failed = 1;
        }
        if (bm_cpu_codec_blake3(a->raw, a->n_bytes, d, NULL) != BM_OK ||
            memcmp(d, a->want_b3, 32u) != 0) {
            a->failed = 1;
        }
        if (bm_cpu_codec_lz4_compress(&desc, a->raw, comp, cap, offs, lens,
                                      NULL, NULL) != BM_OK ||
            bm_cpu_codec_lz4_decompress(&desc, comp, cap, offs, lens, dec,
                                        a->n_bytes, NULL) != BM_OK ||
            memcmp(dec, a->raw, a->n_bytes) != 0) {
            a->failed = 1;
        }
        if (bm_cpu_codec_bitpack_encode((const uint32_t *)a->raw, n_u32, 11u,
                                        bp, bp_sz, NULL) != BM_OK ||
            bm_cpu_codec_bitpack_decode(bp, bp_sz, n_u32, 11u, u32_out,
                                        NULL) != BM_OK) {
            a->failed = 1;
        }
        if (bm_cpu_codec_bss_encode(a->raw, n_u32, BM_CODEC_BSS_F32, dec,
                                    NULL) != BM_OK ||
            bm_cpu_codec_bss_decode(dec, n_u32, BM_CODEC_BSS_F32, u32_out,
                                    NULL) != BM_OK ||
            memcmp(u32_out, a->raw, n_u32 * 4u) != 0) {
            a->failed = 1;
        }
    }
    free(comp);
    free(dec);
    free(offs);
    free(lens);
    free(u32_out);
    free(bp);
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    const size_t n = 131072u;
    uint8_t *raw = (uint8_t *)malloc(n);
    fill_mixed_corpus(raw, n, 0x75A40001ull);
    uint32_t wc = 0u;
    uint8_t wb[32];
    CHECK(bm_cpu_codec_crc32c(raw, n, 0u, &wc, NULL) == BM_OK);
    CHECK(bm_cpu_codec_blake3(raw, n, wb, NULL) == BM_OK);

    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid = i;
        args[i].raw = raw;
        args[i].n_bytes = n;
        args[i].want_crc = wc;
        memcpy(args[i].want_b3, wb, 32u);
        args[i].failed = 0;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].failed == 0);
    }
    free(raw);
}

// ---------------------------------------------------------------------------
// Hardware Metal GPU, Hetero, Canary, Private-Buffer, & TSan Tests
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared_buf(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 0u ? bytes : 16u)
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> make_private_buf(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                      const void *init_data, size_t bytes)
{
    const size_t cap = bytes > 0u ? bytes : 16u;
    id<MTLBuffer> priv =
        [dev newBufferWithLength:cap options:MTLResourceStorageModePrivate];
    if (priv == nil || init_data == NULL || bytes == 0u) {
        return priv;
    }
    id<MTLBuffer> stage =
        [dev newBufferWithBytes:init_data
                         length:bytes
                        options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:stage
             sourceOffset:0
                 toBuffer:priv
        destinationOffset:0
                     size:bytes];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return priv;
}

static void read_private_buf(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             id<MTLBuffer> priv, void *dst, size_t bytes)
{
    if (bytes == 0u) {
        return;
    }
    id<MTLBuffer> stage =
        [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:priv
             sourceOffset:0
                 toBuffer:stage
        destinationOffset:0
                     size:bytes];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, stage.contents, bytes);
}

static void check_canaries(const uint8_t *base, size_t off, size_t len,
                           size_t total_cap)
{
    for (size_t i = 0u; i < off; i++) {
        CHECK(base[i] == 0xA5);
    }
    for (size_t i = off + len; i < total_cap; i++) {
        CHECK(base[i] == 0xA5);
    }
}

static void test_hw_parity_and_extreme_hetero(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_codec *eng_gpu = NULL, *eng_cpu = NULL, *eng_het = NULL,
                 *eng_auto = NULL;
    CHECK(bm_gpu_codec_create((__bridge void *)dev, (__bridge void *)q,
                              BM_CODEC_GPU, &eng_gpu, msg, sizeof msg) ==
          BM_OK);
    CHECK(bm_gpu_codec_create((__bridge void *)dev, (__bridge void *)q,
                              BM_CODEC_CPU, &eng_cpu, msg, sizeof msg) ==
          BM_OK);
    CHECK(bm_gpu_codec_create((__bridge void *)dev, (__bridge void *)q,
                              BM_CODEC_HETERO, &eng_het, msg, sizeof msg) ==
          BM_OK);
    CHECK(bm_gpu_codec_create((__bridge void *)dev, (__bridge void *)q,
                              BM_CODEC_AUTO, &eng_auto, msg, sizeof msg) ==
          BM_OK);

    // Reject invalid split values.
    CHECK(bm_gpu_codec_set_split(eng_het, 1.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_codec_set_split(eng_het, 0.0f / 0.0f) == BM_ERR_ARG);

    const float splits[3] = {0.0f, 0.01f, 0.99f};

    // 1. CRC32C parity across CPU == GPU == HETERO == AUTO + extreme splits.
    {
        static const size_t kLens[] = {0, 1, 9, 63, 129, 4097, 65537, 600017};
        id<MTLBuffer> db = make_shared_buf(dev, 600017u);
        fill_mixed_corpus((uint8_t *)db.contents, 600017u, 0xA01u);
        for (size_t k = 0u; k < sizeof kLens / sizeof kLens[0]; k++) {
            const size_t n = kLens[k];
            const uint32_t init = (k & 1u) ? 0xDEADBEEFu : 0u;
            uint32_t c_ref = 0u, c_gpu = 0u, c_cpu = 0u, c_auto = 0u;
            CHECK(bm_cpu_codec_crc32c(db.contents, n, init, &c_ref, NULL) ==
                  BM_OK);
            CHECK(bm_gpu_codec_crc32c(eng_gpu, (__bridge void *)db, n, init,
                                      &c_gpu, NULL, NULL) == BM_OK);
            CHECK(bm_gpu_codec_crc32c(eng_cpu, (__bridge void *)db, n, init,
                                      &c_cpu, NULL, NULL) == BM_OK);
            CHECK(bm_gpu_codec_crc32c(eng_auto, (__bridge void *)db, n, init,
                                      &c_auto, NULL, NULL) == BM_OK);
            CHECK(c_gpu == c_ref && c_cpu == c_ref && c_auto == c_ref);
            for (int sp = 0; sp < 3; sp++) {
                uint32_t c_het = 0u;
                CHECK(bm_gpu_codec_set_split(eng_het, splits[sp]) == BM_OK);
                CHECK(bm_gpu_codec_crc32c(eng_het, (__bridge void *)db, n, init,
                                          &c_het, NULL, NULL) == BM_OK);
                CHECK(c_het == c_ref);
            }
        }
    }

    // 2. BLAKE3-256 KAT & odd super-group parity (CPU == GPU == HETERO).
    {
        static const size_t kLens[] = {
            0, 1, 63, 64, 65, 1024, 1025, 2048, 65536, 102400, 524288 + 3089,
            1048576 + 17};
        const size_t max_n = 1048576u + 64u;
        id<MTLBuffer> db = make_shared_buf(dev, max_n);
        uint8_t *p = (uint8_t *)db.contents;
        for (size_t i = 0u; i < max_n; i++) {
            p[i] = (uint8_t)(i % 251u);
        }
        for (size_t k = 0u; k < sizeof kLens / sizeof kLens[0]; k++) {
            const size_t n = kLens[k];
            uint8_t d_ref[32], d_gpu[32], d_cpu[32], d_auto[32];
            CHECK(bm_cpu_codec_blake3(p, n, d_ref, NULL) == BM_OK);
            CHECK(bm_gpu_codec_blake3(eng_gpu, (__bridge void *)db, n, d_gpu,
                                      NULL, NULL) == BM_OK);
            CHECK(bm_gpu_codec_blake3(eng_cpu, (__bridge void *)db, n, d_cpu,
                                      NULL, NULL) == BM_OK);
            CHECK(bm_gpu_codec_blake3(eng_auto, (__bridge void *)db, n, d_auto,
                                      NULL, NULL) == BM_OK);
            CHECK(memcmp(d_gpu, d_ref, 32u) == 0);
            CHECK(memcmp(d_cpu, d_ref, 32u) == 0);
            CHECK(memcmp(d_auto, d_ref, 32u) == 0);
            for (int sp = 0; sp < 3; sp++) {
                uint8_t d_het[32];
                CHECK(bm_gpu_codec_set_split(eng_het, splits[sp]) == BM_OK);
                CHECK(bm_gpu_codec_blake3(eng_het, (__bridge void *)db, n,
                                          d_het, NULL, NULL) == BM_OK);
                CHECK(memcmp(d_het, d_ref, 32u) == 0);
            }
        }
    }

    // 3. LZ4 Compress & Decompress across GPU, HETERO (0.01/0.99 on odd 97
    //    chunks!), Apple cross-interop, and 131072/262144 chunk sizes.
    {
        const size_t dec_sc_sz =
            compression_decode_scratch_buffer_size(COMPRESSION_LZ4_RAW);
        void *dec_sc = dec_sc_sz > 0u ? malloc(dec_sc_sz) : NULL;
        static const struct {
            size_t raw_bytes;
            uint32_t chunk_size;
        } kLzCases[] = {
            {97u * 4096u + 137u, 4096u}, // 98 chunks, odd tail
            {65u * 4096u + 17u, 4096u},  // 66 chunks
            {5u * 65536u + 333u, 65536u},
            {3u * 131072u + 77u, 131072u},
            {2u * 262144u + 19u, 262144u},
        };
        for (size_t c = 0u; c < sizeof kLzCases / sizeof kLzCases[0]; c++) {
            bm_codec_lz4_desc desc;
            CHECK(bm_codec_lz4_desc_init(kLzCases[c].raw_bytes,
                                         kLzCases[c].chunk_size, &desc) ==
                  BM_OK);
            const size_t comp_cap = (size_t)bm_codec_lz4_max_comp_bytes(&desc);
            id<MTLBuffer> sb = make_shared_buf(dev, kLzCases[c].raw_bytes);
            id<MTLBuffer> cb = make_shared_buf(dev, comp_cap);
            id<MTLBuffer> ob =
                make_shared_buf(dev, (size_t)desc.n_chunks * sizeof(uint64_t));
            id<MTLBuffer> lb =
                make_shared_buf(dev, (size_t)desc.n_chunks * sizeof(uint32_t));
            id<MTLBuffer> db = make_shared_buf(dev, kLzCases[c].raw_bytes);
            fill_mixed_corpus((uint8_t *)sb.contents, kLzCases[c].raw_bytes,
                              0x124B0000ull + c);

            // GPU compress -> Apple decode + GPU decode + CPU decode
            uint64_t tot = 0ull;
            CHECK(bm_gpu_codec_lz4_compress(
                      eng_gpu, &desc, (__bridge void *)sb, (__bridge void *)cb,
                      (__bridge void *)ob, (__bridge void *)lb, &tot, NULL,
                      NULL) == BM_OK);
            CHECK(tot > 0ull);
            memset(db.contents, 0, kLzCases[c].raw_bytes);
            CHECK(bm_gpu_codec_lz4_decompress(
                      eng_gpu, &desc, (__bridge void *)cb, comp_cap,
                      (__bridge void *)ob, (__bridge void *)lb,
                      (__bridge void *)db, NULL, NULL) == BM_OK);
            CHECK(memcmp(sb.contents, db.contents, kLzCases[c].raw_bytes) == 0);
            // Cross-decode GPU-compressed chunks with Apple Compression.framework!
            const uint64_t *offs = (const uint64_t *)ob.contents;
            const uint32_t *lens = (const uint32_t *)lb.contents;
            for (uint32_t ci = 0u; ci < desc.n_chunks; ci++) {
                const size_t ro = (size_t)ci * desc.chunk_size;
                const size_t rl = (kLzCases[c].raw_bytes - ro > desc.chunk_size)
                                      ? desc.chunk_size
                                      : (kLzCases[c].raw_bytes - ro);
                uint8_t *tmp = (uint8_t *)malloc(rl);
                const size_t got = compression_decode_buffer(
                    tmp, rl, (const uint8_t *)cb.contents + offs[ci], lens[ci],
                    dec_sc, COMPRESSION_LZ4_RAW);
                CHECK(got == rl &&
                      memcmp(tmp, (const uint8_t *)sb.contents + ro, rl) == 0);
                free(tmp);
            }

            // HETERO extreme splits (0.0, 0.01, 0.99) on compress & decompress.
            for (int sp = 0; sp < 3; sp++) {
                CHECK(bm_gpu_codec_set_split(eng_het, splits[sp]) == BM_OK);
                CHECK(bm_gpu_codec_lz4_compress(
                          eng_het, &desc, (__bridge void *)sb,
                          (__bridge void *)cb, (__bridge void *)ob,
                          (__bridge void *)lb, &tot, NULL, NULL) == BM_OK);
                memset(db.contents, 0, kLzCases[c].raw_bytes);
                CHECK(bm_gpu_codec_lz4_decompress(
                          eng_het, &desc, (__bridge void *)cb, comp_cap,
                          (__bridge void *)ob, (__bridge void *)lb,
                          (__bridge void *)db, NULL, NULL) == BM_OK);
                CHECK(memcmp(sb.contents, db.contents, kLzCases[c].raw_bytes) ==
                      0);
            }
        }
        // Corrupt LZ4 chunk must return BM_ERR_ARG on GPU and HETERO!
        {
            bm_codec_lz4_desc desc;
            CHECK(bm_codec_lz4_desc_init(8192u, 4096u, &desc) == BM_OK);
            id<MTLBuffer> cb = make_shared_buf(dev, 64u);
            id<MTLBuffer> ob = make_shared_buf(dev, 16u);
            id<MTLBuffer> lb = make_shared_buf(dev, 8u);
            id<MTLBuffer> db = make_shared_buf(dev, 8192u);
            uint8_t *cp = (uint8_t *)cb.contents;
            cp[0] = 0x40; cp[1] = 1; cp[2] = 2; cp[3] = 3; cp[4] = 4;
            cp[5] = 0; cp[6] = 0; // zero offset = invalid
            ((uint64_t *)ob.contents)[0] = 0ull;
            ((uint64_t *)ob.contents)[1] = 0ull;
            ((uint32_t *)lb.contents)[0] = 7u;
            ((uint32_t *)lb.contents)[1] = 7u;
            CHECK(bm_gpu_codec_lz4_decompress(
                      eng_gpu, &desc, (__bridge void *)cb, 64u,
                      (__bridge void *)ob, (__bridge void *)lb,
                      (__bridge void *)db, NULL, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_codec_set_split(eng_het, 0.5f) == BM_OK);
            CHECK(bm_gpu_codec_lz4_decompress(
                      eng_het, &desc, (__bridge void *)cb, 64u,
                      (__bridge void *)ob, (__bridge void *)lb,
                      (__bridge void *)db, NULL, NULL) == BM_ERR_ARG);
        }
        free(dec_sc);
    }

    // 4. Bit-Packing (all 1..32 widths) CPU == GPU == HETERO bit-identical!
    {
        uint64_t rng = 0xBEEF0011ull;
        const uint64_t n = 4129ull; // 33 blocks (odd!)
        id<MTLBuffer> sb = make_shared_buf(dev, (size_t)n * 4u);
        id<MTLBuffer> pb_cpu = make_shared_buf(dev, (size_t)n * 4u + 512u);
        id<MTLBuffer> pb_gpu = make_shared_buf(dev, (size_t)n * 4u + 512u);
        id<MTLBuffer> pb_het = make_shared_buf(dev, (size_t)n * 4u + 512u);
        id<MTLBuffer> db = make_shared_buf(dev, (size_t)n * 4u);
        uint32_t *sp = (uint32_t *)sb.contents;
        for (uint64_t i = 0ull; i < n; i++) {
            sp[i] = (uint32_t)splitmix64(&rng);
        }
        for (uint32_t bw = 1u; bw <= 32u; bw++) {
            const size_t pbytes = (size_t)bm_codec_bitpack_bytes(n, bw);
            const uint32_t mask = (bw == 32u) ? 0xFFFFFFFFu : ((1u << bw) - 1u);
            CHECK(bm_cpu_codec_bitpack_encode(sp, n, bw, pb_cpu.contents,
                                              pbytes, NULL) == BM_OK);
            CHECK(bm_gpu_codec_bitpack_encode(eng_gpu, (__bridge void *)sb, n,
                                              bw, (__bridge void *)pb_gpu, NULL,
                                              NULL) == BM_OK);
            CHECK(memcmp(pb_cpu.contents, pb_gpu.contents, pbytes) == 0);
            CHECK(bm_gpu_codec_bitpack_decode(eng_gpu, (__bridge void *)pb_gpu,
                                              n, bw, (__bridge void *)db, NULL,
                                              NULL) == BM_OK);
            const uint32_t *dp = (const uint32_t *)db.contents;
            for (uint64_t i = 0ull; i < n; i++) {
                CHECK(dp[i] == (sp[i] & mask));
            }
            if (bw == 1u || bw == 7u || bw == 12u || bw == 16u || bw == 31u ||
                bw == 32u) {
                for (int si = 0; si < 3; si++) {
                    CHECK(bm_gpu_codec_set_split(eng_het, splits[si]) == BM_OK);
                    CHECK(bm_gpu_codec_bitpack_encode(
                              eng_het, (__bridge void *)sb, n, bw,
                              (__bridge void *)pb_het, NULL, NULL) == BM_OK);
                    CHECK(memcmp(pb_cpu.contents, pb_het.contents, pbytes) ==
                          0);
                    memset(db.contents, 0, (size_t)n * 4u);
                    CHECK(bm_gpu_codec_bitpack_decode(
                              eng_het, (__bridge void *)pb_het, n, bw,
                              (__bridge void *)db, NULL, NULL) == BM_OK);
                    for (uint64_t i = 0ull; i < n; i++) {
                        CHECK(dp[i] == (sp[i] & mask));
                    }
                }
            }
        }
    }

    // 5. Delta-FOR CPU == GPU == HETERO (bit-exact blocks + payload) + odd n.
    {
        uint64_t rng = 0xDF041234ull;
        const uint64_t n = 4501ull; // 36 blocks (> 32 for hetero split)
        const uint64_t nb = bm_codec_delta_for_blocks(n);
        const size_t max_p = (size_t)bm_codec_delta_for_max_payload_bytes(n);
        id<MTLBuffer> sb = make_shared_buf(dev, (size_t)n * 4u);
        id<MTLBuffer> bc = make_shared_buf(dev, (size_t)nb * 24u);
        id<MTLBuffer> bg = make_shared_buf(dev, (size_t)nb * 24u);
        id<MTLBuffer> bh = make_shared_buf(dev, (size_t)nb * 24u);
        id<MTLBuffer> pc = make_shared_buf(dev, max_p);
        id<MTLBuffer> pg = make_shared_buf(dev, max_p);
        id<MTLBuffer> ph = make_shared_buf(dev, max_p);
        id<MTLBuffer> db = make_shared_buf(dev, (size_t)n * 4u);
        uint32_t *sp = (uint32_t *)sb.contents;
        uint32_t acc = 0xFFFFFF80u;
        for (uint64_t i = 0ull; i < n; i++) {
            sp[i] = acc;
            acc += ((i >> 7) % 3u == 0u)
                       ? 5u
                       : (10u + (uint32_t)(splitmix64(&rng) & 0xFFu));
        }
        uint64_t tc = 0ull, tg = 0ull, th = 0ull;
        CHECK(bm_cpu_codec_delta_for_encode(
                  sp, n, (bm_codec_dfor_block *)bc.contents, pc.contents, max_p,
                  &tc, NULL) == BM_OK);
        CHECK(bm_gpu_codec_delta_for_encode(
                  eng_gpu, (__bridge void *)sb, n, (__bridge void *)bg,
                  (__bridge void *)pg, &tg, NULL, NULL) == BM_OK);
        CHECK(tg == tc);
        CHECK(memcmp(bc.contents, bg.contents, (size_t)nb * 24u) == 0);
        CHECK(memcmp(pc.contents, pg.contents, (size_t)tc) == 0);
        CHECK(bm_gpu_codec_delta_for_decode(eng_gpu, (__bridge void *)bg,
                                            (__bridge void *)pg, (size_t)tg, n,
                                            (__bridge void *)db, NULL,
                                            NULL) == BM_OK);
        CHECK(memcmp(sb.contents, db.contents, (size_t)n * 4u) == 0);

        for (int si = 0; si < 3; si++) {
            CHECK(bm_gpu_codec_set_split(eng_het, splits[si]) == BM_OK);
            CHECK(bm_gpu_codec_delta_for_encode(
                      eng_het, (__bridge void *)sb, n, (__bridge void *)bh,
                      (__bridge void *)ph, &th, NULL, NULL) == BM_OK);
            CHECK(th == tc);
            CHECK(memcmp(bc.contents, bh.contents, (size_t)nb * 24u) == 0);
            CHECK(memcmp(pc.contents, ph.contents, (size_t)tc) == 0);
            memset(db.contents, 0, (size_t)n * 4u);
            CHECK(bm_gpu_codec_delta_for_decode(
                      eng_het, (__bridge void *)bh, (__bridge void *)ph,
                      (size_t)th, n, (__bridge void *)db, NULL, NULL) == BM_OK);
            CHECK(memcmp(sb.contents, db.contents, (size_t)n * 4u) == 0);
        }
    }

    // 6. Parquet BSS (FP32 & FP64) CPU == GPU == HETERO on aligned & odd sizes!
    {
        static const uint64_t kLens[] = {1,    3,    17,   385,   513,
                                         516,  4096, 4099, 65539};
        for (int dt_i = 0; dt_i < 2; dt_i++) {
            const bm_codec_bss_dtype dt =
                dt_i == 0 ? BM_CODEC_BSS_F32 : BM_CODEC_BSS_F64;
            const size_t eb = dt_i == 0 ? 4u : 8u;
            for (size_t k = 0u; k < sizeof kLens / sizeof kLens[0]; k++) {
                const uint64_t n = kLens[k];
                const size_t bytes = (size_t)n * eb;
                id<MTLBuffer> sb = make_shared_buf(dev, bytes);
                id<MTLBuffer> ec = make_shared_buf(dev, bytes);
                id<MTLBuffer> eg = make_shared_buf(dev, bytes);
                id<MTLBuffer> eh = make_shared_buf(dev, bytes);
                id<MTLBuffer> db = make_shared_buf(dev, bytes);
                fill_mixed_corpus((uint8_t *)sb.contents, bytes,
                                  0xB55A0000ull + k + (uint64_t)dt_i * 55u);
                CHECK(bm_cpu_codec_bss_encode(sb.contents, n, dt, ec.contents,
                                              NULL) == BM_OK);
                CHECK(bm_gpu_codec_bss_encode(eng_gpu, (__bridge void *)sb, n,
                                              dt, (__bridge void *)eg, NULL,
                                              NULL) == BM_OK);
                CHECK(memcmp(ec.contents, eg.contents, bytes) == 0);
                CHECK(bm_gpu_codec_bss_decode(eng_gpu, (__bridge void *)eg, n,
                                              dt, (__bridge void *)db, NULL,
                                              NULL) == BM_OK);
                CHECK(memcmp(sb.contents, db.contents, bytes) == 0);
                for (int si = 0; si < 3; si++) {
                    CHECK(bm_gpu_codec_set_split(eng_het, splits[si]) == BM_OK);
                    CHECK(bm_gpu_codec_bss_encode(
                              eng_het, (__bridge void *)sb, n, dt,
                              (__bridge void *)eh, NULL, NULL) == BM_OK);
                    CHECK(memcmp(ec.contents, eh.contents, bytes) == 0);
                    memset(db.contents, 0, bytes);
                    CHECK(bm_gpu_codec_bss_decode(
                              eng_het, (__bridge void *)eh, n, dt,
                              (__bridge void *)db, NULL, NULL) == BM_OK);
                    CHECK(memcmp(sb.contents, db.contents, bytes) == 0);
                }
            }
        }
    }

    bm_gpu_codec_free(eng_gpu);
    bm_gpu_codec_free(eng_cpu);
    bm_gpu_codec_free(eng_het);
    bm_gpu_codec_free(eng_auto);
}

static void test_hw_encode_canaries_and_chaining(id<MTLDevice> dev,
                                                 id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_codec *eng = NULL;
    CHECK(bm_gpu_codec_create((__bridge void *)dev, (__bridge void *)q,
                              BM_CODEC_GPU, &eng, msg, sizeof msg) == BM_OK);

    // Every public _encode API tested at non-zero offsets with 0xA5 guard
    // canaries right at [0, off) and [off + documented_bytes, cap) — AND
    // chained inside ONE single MTLCommandBuffer!
    const uint64_t n_u32 = 515ull; // odd element count
    const size_t raw_bytes = (size_t)n_u32 * 4u;
    const uint32_t bw = 13u;
    const size_t bp_bytes = (size_t)bm_codec_bitpack_bytes(n_u32, bw);
    const uint64_t df_nb = bm_codec_delta_for_blocks(n_u32);
    const size_t df_blk_bytes = (size_t)df_nb * sizeof(bm_codec_dfor_block);
    const size_t df_pay_cap = (size_t)bm_codec_delta_for_max_payload_bytes(n_u32);

    bm_codec_lz4_desc lzd;
    CHECK(bm_codec_lz4_desc_init(raw_bytes, 4096u, &lzd) == BM_OK);
    const size_t lz_cap = (size_t)bm_codec_lz4_max_comp_bytes(&lzd);

    const size_t pad = 64u;
    const size_t off4 = 20u; // non-zero 4B aligned
    const size_t off8 = 24u; // non-zero 8B aligned
    const size_t off1 = 19u; // non-zero 1B aligned (odd!)

    id<MTLBuffer> b_src = make_shared_buf(dev, off4 + raw_bytes + pad);
    id<MTLBuffer> b_bp = make_shared_buf(dev, off4 + bp_bytes + pad);
    id<MTLBuffer> b_bp_out = make_shared_buf(dev, off4 + raw_bytes + pad);
    id<MTLBuffer> b_bss_enc = make_shared_buf(dev, off1 + raw_bytes + pad);
    id<MTLBuffer> b_bss_dec = make_shared_buf(dev, off1 + raw_bytes + pad);
    id<MTLBuffer> b_lz_comp = make_shared_buf(dev, off1 + lz_cap + pad);
    id<MTLBuffer> b_lz_off =
        make_shared_buf(dev, off8 + (size_t)lzd.n_chunks * 8u + pad);
    id<MTLBuffer> b_lz_len =
        make_shared_buf(dev, off4 + (size_t)lzd.n_chunks * 4u + pad);
    id<MTLBuffer> b_lz_dec = make_shared_buf(dev, off1 + raw_bytes + pad);
    id<MTLBuffer> b_lz_err = make_shared_buf(dev, off4 + 4u + pad);
    id<MTLBuffer> b_df_blk = make_shared_buf(dev, off8 + df_blk_bytes + pad);
    id<MTLBuffer> b_df_pay = make_shared_buf(dev, off4 + df_pay_cap + pad);
    id<MTLBuffer> b_df_tot = make_shared_buf(dev, off8 + 8u + pad);
    id<MTLBuffer> b_df_dec = make_shared_buf(dev, off4 + raw_bytes + pad);
    id<MTLBuffer> b_df_err = make_shared_buf(dev, off4 + 4u + pad);
    id<MTLBuffer> b_crc = make_shared_buf(dev, off4 + 4u + pad);
    id<MTLBuffer> b_b3 = make_shared_buf(dev, off1 + 32u + pad);

    id<MTLBuffer> all_out[] = {
        b_bp, b_bp_out, b_bss_enc, b_bss_dec, b_lz_comp, b_lz_off, b_lz_len,
        b_lz_dec, b_lz_err, b_df_blk, b_df_pay, b_df_tot, b_df_dec, b_df_err,
        b_crc, b_b3};
    for (size_t i = 0u; i < sizeof all_out / sizeof all_out[0]; i++) {
        memset(all_out[i].contents, 0xA5, all_out[i].length);
    }

    uint64_t rng = 0xCA4A4101ull;
    uint32_t *src_p = (uint32_t *)((uint8_t *)b_src.contents + off4);
    for (uint64_t i = 0ull; i < n_u32; i++) {
        src_p[i] = (uint32_t)(splitmix64(&rng) & ((1u << bw) - 1u));
    }

    // Chain ALL 10 _encode ops inside ONE single MTLCommandBuffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(cb != nil);
    CHECK(bm_gpu_codec_bitpack_encode_encode(
              eng, (__bridge void *)cb, (__bridge void *)b_src, off4, n_u32, bw,
              (__bridge void *)b_bp, off4) == BM_OK);
    CHECK(bm_gpu_codec_bitpack_decode_encode(
              eng, (__bridge void *)cb, (__bridge void *)b_bp, off4, n_u32, bw,
              (__bridge void *)b_bp_out, off4) == BM_OK);
    CHECK(bm_gpu_codec_bss_encode_encode(
              eng, (__bridge void *)cb, (__bridge void *)b_bp_out, off4, n_u32,
              BM_CODEC_BSS_F32, (__bridge void *)b_bss_enc, off1) == BM_OK);
    CHECK(bm_gpu_codec_bss_decode_encode(
              eng, (__bridge void *)cb, (__bridge void *)b_bss_enc, off1, n_u32,
              BM_CODEC_BSS_F32, (__bridge void *)b_bss_dec, off1) == BM_OK);
    CHECK(bm_gpu_codec_lz4_compress_encode(
              eng, (__bridge void *)cb, &lzd, (__bridge void *)b_bss_dec, off1,
              (__bridge void *)b_lz_comp, off1, (__bridge void *)b_lz_off, off8,
              (__bridge void *)b_lz_len, off4) == BM_OK);
    CHECK(bm_gpu_codec_lz4_decompress_encode(
              eng, (__bridge void *)cb, &lzd, (__bridge void *)b_lz_comp, off1,
              lz_cap, (__bridge void *)b_lz_off, off8,
              (__bridge void *)b_lz_len, off4, (__bridge void *)b_lz_dec, off1,
              (__bridge void *)b_lz_err, off4) == BM_OK);
    CHECK(bm_gpu_codec_delta_for_encode_encode(
              eng, (__bridge void *)cb, (__bridge void *)b_bp_out, off4, n_u32,
              (__bridge void *)b_df_blk, off8, (__bridge void *)b_df_pay, off4,
              (__bridge void *)b_df_tot, off8) == BM_OK);
    CHECK(bm_gpu_codec_delta_for_decode_encode(
              eng, (__bridge void *)cb, (__bridge void *)b_df_blk, off8,
              (__bridge void *)b_df_pay, off4, df_pay_cap, n_u32,
              (__bridge void *)b_df_dec, off4, (__bridge void *)b_df_err,
              off4) == BM_OK);
    CHECK(bm_gpu_codec_crc32c_encode(
              eng, (__bridge void *)cb, (__bridge void *)b_lz_dec, off1,
              raw_bytes, 0x13572468u, (__bridge void *)b_crc, off4) == BM_OK);
    CHECK(bm_gpu_codec_blake3_encode(eng, (__bridge void *)cb,
                                     (__bridge void *)b_lz_dec, off1, raw_bytes,
                                     (__bridge void *)b_b3, off1) == BM_OK);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Verify exact values + EVERY canary byte untouched!
    CHECK(memcmp((uint8_t *)b_bp_out.contents + off4, src_p, raw_bytes) == 0);
    CHECK(memcmp((uint8_t *)b_bss_dec.contents + off1, src_p, raw_bytes) == 0);
    CHECK(memcmp((uint8_t *)b_lz_dec.contents + off1, src_p, raw_bytes) == 0);
    CHECK(*(const uint32_t *)((const uint8_t *)b_lz_err.contents + off4) == 0u);
    CHECK(memcmp((uint8_t *)b_df_dec.contents + off4, src_p, raw_bytes) == 0);
    CHECK(*(const uint32_t *)((const uint8_t *)b_df_err.contents + off4) == 0u);
    const uint64_t df_tot =
        *(const uint64_t *)((const uint8_t *)b_df_tot.contents + off8);
    CHECK(df_tot <= df_pay_cap);

    uint32_t ref_crc = 0u;
    uint8_t ref_b3[32];
    CHECK(bm_cpu_codec_crc32c(src_p, raw_bytes, 0x13572468u, &ref_crc, NULL) ==
          BM_OK);
    CHECK(bm_cpu_codec_blake3(src_p, raw_bytes, ref_b3, NULL) == BM_OK);
    CHECK(*(const uint32_t *)((const uint8_t *)b_crc.contents + off4) ==
          ref_crc);
    CHECK(memcmp((const uint8_t *)b_b3.contents + off1, ref_b3, 32u) == 0);

    check_canaries((const uint8_t *)b_bp.contents, off4, bp_bytes,
                   b_bp.length);
    check_canaries((const uint8_t *)b_bp_out.contents, off4, raw_bytes,
                   b_bp_out.length);
    check_canaries((const uint8_t *)b_bss_enc.contents, off1, raw_bytes,
                   b_bss_enc.length);
    check_canaries((const uint8_t *)b_bss_dec.contents, off1, raw_bytes,
                   b_bss_dec.length);
    check_canaries((const uint8_t *)b_lz_comp.contents, off1, lz_cap,
                   b_lz_comp.length);
    check_canaries((const uint8_t *)b_lz_off.contents, off8,
                   (size_t)lzd.n_chunks * 8u, b_lz_off.length);
    check_canaries((const uint8_t *)b_lz_len.contents, off4,
                   (size_t)lzd.n_chunks * 4u, b_lz_len.length);
    check_canaries((const uint8_t *)b_lz_dec.contents, off1, raw_bytes,
                   b_lz_dec.length);
    check_canaries((const uint8_t *)b_lz_err.contents, off4, 4u,
                   b_lz_err.length);
    check_canaries((const uint8_t *)b_df_blk.contents, off8, df_blk_bytes,
                   b_df_blk.length);
    check_canaries((const uint8_t *)b_df_pay.contents, off4, df_tot,
                   b_df_pay.length);
    check_canaries((const uint8_t *)b_df_tot.contents, off8, 8u,
                   b_df_tot.length);
    check_canaries((const uint8_t *)b_df_dec.contents, off4, raw_bytes,
                   b_df_dec.length);
    check_canaries((const uint8_t *)b_df_err.contents, off4, 4u,
                   b_df_err.length);
    check_canaries((const uint8_t *)b_crc.contents, off4, 4u, b_crc.length);
    check_canaries((const uint8_t *)b_b3.contents, off1, 32u, b_b3.length);

    bm_gpu_codec_free(eng);
}

static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_codec *eng_gpu = NULL, *eng_cpu = NULL, *eng_het = NULL,
                 *eng_auto = NULL;
    CHECK(bm_gpu_codec_create((__bridge void *)dev, (__bridge void *)q,
                              BM_CODEC_GPU, &eng_gpu, msg, sizeof msg) ==
          BM_OK);
    CHECK(bm_gpu_codec_create((__bridge void *)dev, (__bridge void *)q,
                              BM_CODEC_CPU, &eng_cpu, msg, sizeof msg) ==
          BM_OK);
    CHECK(bm_gpu_codec_create((__bridge void *)dev, (__bridge void *)q,
                              BM_CODEC_HETERO, &eng_het, msg, sizeof msg) ==
          BM_OK);
    CHECK(bm_gpu_codec_create((__bridge void *)dev, (__bridge void *)q,
                              BM_CODEC_AUTO, &eng_auto, msg, sizeof msg) ==
          BM_OK);

    const uint64_t n = 4096ull;
    const size_t raw_b = (size_t)n * 4u; // 16 KiB
    uint8_t *raw = (uint8_t *)malloc(raw_b);
    fill_mixed_corpus(raw, raw_b, 0x9417A7Eull);

    uint32_t want_crc = 0u;
    uint8_t want_b3[32];
    CHECK(bm_cpu_codec_crc32c(raw, raw_b, 0u, &want_crc, NULL) == BM_OK);
    CHECK(bm_cpu_codec_blake3(raw, raw_b, want_b3, NULL) == BM_OK);

    id<MTLBuffer> p_raw = make_private_buf(dev, q, raw, raw_b);
    id<MTLBuffer> s_raw = make_shared_buf(dev, raw_b);
    memcpy(s_raw.contents, raw, raw_b);

    // 1. CRC32C & BLAKE3 private buffer checks
    {
        uint32_t c = 0u;
        uint8_t d[32];
        CHECK(bm_gpu_codec_crc32c(eng_cpu, (__bridge void *)p_raw, raw_b, 0u,
                                  &c, NULL, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_codec_crc32c(eng_het, (__bridge void *)p_raw, raw_b, 0u,
                                  &c, NULL, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_codec_crc32c(eng_gpu, (__bridge void *)p_raw, raw_b, 0u,
                                  &c, NULL, NULL) == BM_OK &&
              c == want_crc);
        c = 0u;
        CHECK(bm_gpu_codec_crc32c(eng_auto, (__bridge void *)p_raw, raw_b, 0u,
                                  &c, NULL, NULL) == BM_OK &&
              c == want_crc);

        CHECK(bm_gpu_codec_blake3(eng_cpu, (__bridge void *)p_raw, raw_b, d,
                                  NULL, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_codec_blake3(eng_het, (__bridge void *)p_raw, raw_b, d,
                                  NULL, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_codec_blake3(eng_gpu, (__bridge void *)p_raw, raw_b, d,
                                  NULL, NULL) == BM_OK &&
              memcmp(d, want_b3, 32u) == 0);
        memset(d, 0, 32u);
        CHECK(bm_gpu_codec_blake3(eng_auto, (__bridge void *)p_raw, raw_b, d,
                                  NULL, NULL) == BM_OK &&
              memcmp(d, want_b3, 32u) == 0);
    }

    // 2. LZ4 Compress & Decompress: test EVERY single buffer slot private!
    {
        bm_codec_lz4_desc lzd;
        CHECK(bm_codec_lz4_desc_init(raw_b, 4096u, &lzd) == BM_OK);
        const size_t ccap = (size_t)bm_codec_lz4_max_comp_bytes(&lzd);
        const size_t osz = (size_t)lzd.n_chunks * 8u;
        const size_t lsz = (size_t)lzd.n_chunks * 4u;
        id<MTLBuffer> s_c = make_shared_buf(dev, ccap);
        id<MTLBuffer> s_o = make_shared_buf(dev, osz);
        id<MTLBuffer> s_l = make_shared_buf(dev, lsz);
        id<MTLBuffer> s_d = make_shared_buf(dev, raw_b);
        id<MTLBuffer> p_c = make_private_buf(dev, q, NULL, ccap);
        id<MTLBuffer> p_o = make_private_buf(dev, q, NULL, osz);
        id<MTLBuffer> p_l = make_private_buf(dev, q, NULL, lsz);
        id<MTLBuffer> p_d = make_private_buf(dev, q, NULL, raw_b);

        // Compress: all 4 slots private one-by-one rejected under CPU/HETERO
        for (int slot = 0; slot < 4; slot++) {
            id<MTLBuffer> b0 = (slot == 0) ? p_raw : s_raw;
            id<MTLBuffer> b1 = (slot == 1) ? p_c : s_c;
            id<MTLBuffer> b2 = (slot == 2) ? p_o : s_o;
            id<MTLBuffer> b3 = (slot == 3) ? p_l : s_l;
            CHECK(bm_gpu_codec_lz4_compress(
                      eng_cpu, &lzd, (__bridge void *)b0, (__bridge void *)b1,
                      (__bridge void *)b2, (__bridge void *)b3, NULL, NULL,
                      NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_codec_lz4_compress(
                      eng_het, &lzd, (__bridge void *)b0, (__bridge void *)b1,
                      (__bridge void *)b2, (__bridge void *)b3, NULL, NULL,
                      NULL) == BM_ERR_ARG);
        }
        // All 4 slots private succeeds under GPU & AUTO!
        uint64_t tot = 0ull;
        CHECK(bm_gpu_codec_lz4_compress(
                  eng_auto, &lzd, (__bridge void *)p_raw, (__bridge void *)p_c,
                  (__bridge void *)p_o, (__bridge void *)p_l, &tot, NULL,
                  NULL) == BM_OK &&
              tot > 0ull);

        // Decompress: all 4 slots private one-by-one rejected under CPU/HETERO
        CHECK(bm_gpu_codec_lz4_compress(
                  eng_gpu, &lzd, (__bridge void *)s_raw, (__bridge void *)s_c,
                  (__bridge void *)s_o, (__bridge void *)s_l, NULL, NULL,
                  NULL) == BM_OK);
        for (int slot = 0; slot < 4; slot++) {
            id<MTLBuffer> b0 = (slot == 0) ? p_c : s_c;
            id<MTLBuffer> b1 = (slot == 1) ? p_o : s_o;
            id<MTLBuffer> b2 = (slot == 2) ? p_l : s_l;
            id<MTLBuffer> b3 = (slot == 3) ? p_d : s_d;
            CHECK(bm_gpu_codec_lz4_decompress(
                      eng_cpu, &lzd, (__bridge void *)b0, ccap,
                      (__bridge void *)b1, (__bridge void *)b2,
                      (__bridge void *)b3, NULL, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_codec_lz4_decompress(
                      eng_het, &lzd, (__bridge void *)b0, ccap,
                      (__bridge void *)b1, (__bridge void *)b2,
                      (__bridge void *)b3, NULL, NULL) == BM_ERR_ARG);
        }
        // All 4 slots private succeeds under GPU & AUTO and matches raw!
        CHECK(bm_gpu_codec_lz4_decompress(
                  eng_auto, &lzd, (__bridge void *)p_c, ccap,
                  (__bridge void *)p_o, (__bridge void *)p_l,
                  (__bridge void *)p_d, NULL, NULL) == BM_OK);
        uint8_t *rb = (uint8_t *)malloc(raw_b);
        read_private_buf(dev, q, p_d, rb, raw_b);
        CHECK(memcmp(rb, raw, raw_b) == 0);
        free(rb);
    }

    // 3. BitPack, Delta-FOR, & BSS every-slot private rejection & GPU/AUTO pass
    {
        const uint32_t bw = 12u;
        const size_t pkb = (size_t)bm_codec_bitpack_bytes(n, bw);
        id<MTLBuffer> s_pk = make_shared_buf(dev, pkb);
        id<MTLBuffer> p_pk = make_private_buf(dev, q, NULL, pkb);
        id<MTLBuffer> s_out = make_shared_buf(dev, raw_b);
        id<MTLBuffer> p_out = make_private_buf(dev, q, NULL, raw_b);

        for (int slot = 0; slot < 2; slot++) {
            id<MTLBuffer> a = (slot == 0) ? p_raw : s_raw;
            id<MTLBuffer> b = (slot == 1) ? p_pk : s_pk;
            CHECK(bm_gpu_codec_bitpack_encode(eng_cpu, (__bridge void *)a, n,
                                              bw, (__bridge void *)b, NULL,
                                              NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_codec_bitpack_encode(eng_het, (__bridge void *)a, n,
                                              bw, (__bridge void *)b, NULL,
                                              NULL) == BM_ERR_ARG);
            id<MTLBuffer> c = (slot == 0) ? p_pk : s_pk;
            id<MTLBuffer> d = (slot == 1) ? p_out : s_out;
            CHECK(bm_gpu_codec_bitpack_decode(eng_cpu, (__bridge void *)c, n,
                                              bw, (__bridge void *)d, NULL,
                                              NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_codec_bitpack_decode(eng_het, (__bridge void *)c, n,
                                              bw, (__bridge void *)d, NULL,
                                              NULL) == BM_ERR_ARG);
            id<MTLBuffer> e = (slot == 0) ? p_raw : s_raw;
            id<MTLBuffer> f = (slot == 1) ? p_out : s_out;
            CHECK(bm_gpu_codec_bss_encode(eng_cpu, (__bridge void *)e, n,
                                          BM_CODEC_BSS_F32, (__bridge void *)f,
                                          NULL, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_codec_bss_encode(eng_het, (__bridge void *)e, n,
                                          BM_CODEC_BSS_F32, (__bridge void *)f,
                                          NULL, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_codec_bss_decode(eng_cpu, (__bridge void *)e, n,
                                          BM_CODEC_BSS_F32, (__bridge void *)f,
                                          NULL, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_codec_bss_decode(eng_het, (__bridge void *)e, n,
                                          BM_CODEC_BSS_F32, (__bridge void *)f,
                                          NULL, NULL) == BM_ERR_ARG);
        }
        CHECK(bm_gpu_codec_bitpack_encode(eng_auto, (__bridge void *)p_raw, n,
                                          bw, (__bridge void *)p_pk, NULL,
                                          NULL) == BM_OK);
        CHECK(bm_gpu_codec_bitpack_decode(eng_auto, (__bridge void *)p_pk, n,
                                          bw, (__bridge void *)p_out, NULL,
                                          NULL) == BM_OK);
        CHECK(bm_gpu_codec_bss_encode(eng_auto, (__bridge void *)p_raw, n,
                                      BM_CODEC_BSS_F32, (__bridge void *)p_out,
                                      NULL, NULL) == BM_OK);
        CHECK(bm_gpu_codec_bss_decode(eng_auto, (__bridge void *)p_out, n,
                                      BM_CODEC_BSS_F32, (__bridge void *)p_raw,
                                      NULL, NULL) == BM_OK);
        uint8_t *rb = (uint8_t *)malloc(raw_b);
        read_private_buf(dev, q, p_raw, rb, raw_b);
        CHECK(memcmp(rb, raw, raw_b) == 0);

        // Delta-FOR all 3 slots private matrix
        const uint64_t nb = bm_codec_delta_for_blocks(n);
        const size_t max_p = (size_t)bm_codec_delta_for_max_payload_bytes(n);
        id<MTLBuffer> s_blk = make_shared_buf(dev, (size_t)nb * 24u);
        id<MTLBuffer> p_blk = make_private_buf(dev, q, NULL, (size_t)nb * 24u);
        id<MTLBuffer> s_pay = make_shared_buf(dev, max_p);
        id<MTLBuffer> p_pay = make_private_buf(dev, q, NULL, max_p);
        for (int slot = 0; slot < 3; slot++) {
            id<MTLBuffer> a = (slot == 0) ? p_raw : s_raw;
            id<MTLBuffer> b = (slot == 1) ? p_blk : s_blk;
            id<MTLBuffer> c = (slot == 2) ? p_pay : s_pay;
            CHECK(bm_gpu_codec_delta_for_encode(
                      eng_cpu, (__bridge void *)a, n, (__bridge void *)b,
                      (__bridge void *)c, NULL, NULL, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_codec_delta_for_encode(
                      eng_het, (__bridge void *)a, n, (__bridge void *)b,
                      (__bridge void *)c, NULL, NULL, NULL) == BM_ERR_ARG);
            id<MTLBuffer> d0 = (slot == 0) ? p_blk : s_blk;
            id<MTLBuffer> d1 = (slot == 1) ? p_pay : s_pay;
            id<MTLBuffer> d2 = (slot == 2) ? p_out : s_out;
            CHECK(bm_gpu_codec_delta_for_decode(
                      eng_cpu, (__bridge void *)d0, (__bridge void *)d1, max_p,
                      n, (__bridge void *)d2, NULL, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_codec_delta_for_decode(
                      eng_het, (__bridge void *)d0, (__bridge void *)d1, max_p,
                      n, (__bridge void *)d2, NULL, NULL) == BM_ERR_ARG);
        }
        uint64_t ptot = 0ull;
        CHECK(bm_gpu_codec_delta_for_encode(
                  eng_auto, (__bridge void *)p_raw, n, (__bridge void *)p_blk,
                  (__bridge void *)p_pay, &ptot, NULL, NULL) == BM_OK);
        CHECK(bm_gpu_codec_delta_for_decode(
                  eng_auto, (__bridge void *)p_blk, (__bridge void *)p_pay,
                  (size_t)ptot, n, (__bridge void *)p_out, NULL, NULL) ==
              BM_OK);
        read_private_buf(dev, q, p_out, rb, raw_b);
        CHECK(memcmp(rb, raw, raw_b) == 0);
        free(rb);
    }

    free(raw);
    bm_gpu_codec_free(eng_gpu);
    bm_gpu_codec_free(eng_cpu);
    bm_gpu_codec_free(eng_het);
    bm_gpu_codec_free(eng_auto);
}

typedef struct hw_tsan_arg {
    bm_gpu_codec *eng;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    id<MTLBuffer> src_buf;
    size_t n_bytes;
    uint32_t want_crc;
    uint8_t want_b3[32];
    int failed;
} hw_tsan_arg;

static void *hw_tsan_worker(void *p)
{
    @autoreleasepool {
        hw_tsan_arg *a = (hw_tsan_arg *)p;
        bm_codec_lz4_desc lzd;
        bm_codec_lz4_desc_init(a->n_bytes, 16384u, &lzd);
        const size_t ccap = (size_t)bm_codec_lz4_max_comp_bytes(&lzd);
        const uint64_t n_u32 = a->n_bytes / 4u;
        const size_t pkb = (size_t)bm_codec_bitpack_bytes(n_u32, 12u);

        id<MTLBuffer> b_c = make_shared_buf(a->dev, ccap);
        id<MTLBuffer> b_o = make_shared_buf(a->dev, (size_t)lzd.n_chunks * 8u);
        id<MTLBuffer> b_l = make_shared_buf(a->dev, (size_t)lzd.n_chunks * 4u);
        id<MTLBuffer> b_d = make_shared_buf(a->dev, a->n_bytes);
        id<MTLBuffer> b_pk = make_shared_buf(a->dev, pkb);
        id<MTLBuffer> b_crc = make_shared_buf(a->dev, 16u);
        id<MTLBuffer> b_b3 = make_shared_buf(a->dev, 64u);

        for (int iter = 0; iter < 4; iter++) {
            uint32_t c = 0u;
            uint8_t d[32];
            if (bm_gpu_codec_crc32c(a->eng, (__bridge void *)a->src_buf,
                                    a->n_bytes, 0u, &c, NULL, NULL) != BM_OK ||
                c != a->want_crc) {
                a->failed = 1;
            }
            if (bm_gpu_codec_blake3(a->eng, (__bridge void *)a->src_buf,
                                    a->n_bytes, d, NULL, NULL) != BM_OK ||
                memcmp(d, a->want_b3, 32u) != 0) {
                a->failed = 1;
            }
            if (bm_gpu_codec_lz4_compress(
                    a->eng, &lzd, (__bridge void *)a->src_buf,
                    (__bridge void *)b_c, (__bridge void *)b_o,
                    (__bridge void *)b_l, NULL, NULL, NULL) != BM_OK ||
                bm_gpu_codec_lz4_decompress(
                    a->eng, &lzd, (__bridge void *)b_c, ccap,
                    (__bridge void *)b_o, (__bridge void *)b_l,
                    (__bridge void *)b_d, NULL, NULL) != BM_OK ||
                memcmp(b_d.contents, a->src_buf.contents, a->n_bytes) != 0) {
                a->failed = 1;
            }
            if (bm_gpu_codec_bitpack_encode(
                    a->eng, (__bridge void *)a->src_buf, n_u32, 12u,
                    (__bridge void *)b_pk, NULL, NULL) != BM_OK ||
                bm_gpu_codec_bss_encode(
                    a->eng, (__bridge void *)a->src_buf, n_u32,
                    BM_CODEC_BSS_F32, (__bridge void *)b_d, NULL, NULL) !=
                    BM_OK) {
                a->failed = 1;
            }
            // Also exercise per-slot MTLSharedEvent _encode scratch pool
            // concurrently from 4 threads on their own command buffers!
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            if (cb == nil ||
                bm_gpu_codec_crc32c_encode(
                    a->eng, (__bridge void *)cb, (__bridge void *)a->src_buf,
                    0u, a->n_bytes, 0u, (__bridge void *)b_crc, 0u) != BM_OK ||
                bm_gpu_codec_blake3_encode(
                    a->eng, (__bridge void *)cb, (__bridge void *)a->src_buf,
                    0u, a->n_bytes, (__bridge void *)b_b3, 0u) != BM_OK) {
                a->failed = 1;
            } else {
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted ||
                    *(const uint32_t *)b_crc.contents != a->want_crc ||
                    memcmp(b_b3.contents, a->want_b3, 32u) != 0) {
                    a->failed = 1;
                }
            }
        }
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_codec *eng = NULL;
    CHECK(bm_gpu_codec_create((__bridge void *)dev, (__bridge void *)q,
                              BM_CODEC_HETERO, &eng, msg, sizeof msg) == BM_OK);

    const size_t n = 589824u; // 576 KiB -> exercises HETERO BLAKE3 + LZ4 + BSS
    id<MTLBuffer> sb = make_shared_buf(dev, n);
    fill_mixed_corpus((uint8_t *)sb.contents, n, 0x75A4F00Dull);
    uint32_t wc = 0u;
    uint8_t wb[32];
    CHECK(bm_cpu_codec_crc32c(sb.contents, n, 0u, &wc, NULL) == BM_OK);
    CHECK(bm_cpu_codec_blake3(sb.contents, n, wb, NULL) == BM_OK);

    pthread_t th[4];
    hw_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].eng = eng;
        args[i].dev = dev;
        args[i].q = q;
        args[i].src_buf = sb;
        args[i].n_bytes = n;
        args[i].want_crc = wc;
        memcpy(args[i].want_b3, wb, 32u);
        args[i].failed = 0;
        CHECK(pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].failed == 0);
    }

    bm_gpu_codec_free(eng);
}

// AUTO's LZ4 cut depends on the chunk size: below 64 KiB chunks the CPU takes
// under 12 MiB of input, at 64 KiB and above under 64 MiB. The route is read
// off info.gpu_ns, which is 0.0 exactly when no command buffer ran, so nothing
// here is timed and ambient load cannot move it. Every descriptor below has its
// own (raw_bytes, chunk_size) key and the splitter starts each key at its
// default fraction, so "not the CPU" means a real GPU share.
static void test_hw_lz4_auto_chunk_cut(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_codec *eng = NULL;
    CHECK(bm_gpu_codec_create((__bridge void *)dev, (__bridge void *)q,
                              BM_CODEC_AUTO, &eng, msg, sizeof msg) == BM_OK);
    if (eng == NULL) {
        return;
    }

    static const struct {
        uint64_t raw_bytes;
        uint32_t chunk;
        int cpu;
    } cases[] = {
        {4ull << 20, 4096u, 1},   // 4 KiB chunks, under the 12 MiB cut
        {8ull << 20, 4096u, 1},   // top of the small-chunk CPU band
        {12ull << 20, 4096u, 0},  // at the cut: back to the chunk-count route
        {16ull << 20, 16384u, 0}, // 16 KiB chunks are past the same cut
        {16ull << 20, 65536u, 1}, // 64 KiB chunks keep the 64 MiB cut
    };

    for (size_t c = 0u; c < sizeof cases / sizeof cases[0]; c++) {
        bm_codec_lz4_desc d;
        CHECK(bm_codec_lz4_desc_init(cases[c].raw_bytes, cases[c].chunk, &d) ==
              BM_OK);
        const size_t raw_b = (size_t)d.raw_bytes;
        const size_t cap = (size_t)bm_codec_lz4_max_comp_bytes(&d);
        id<MTLBuffer> sb = make_shared_buf(dev, raw_b);
        id<MTLBuffer> cb = make_shared_buf(dev, cap);
        id<MTLBuffer> ob = make_shared_buf(dev, (size_t)d.n_chunks * 8u);
        id<MTLBuffer> lb = make_shared_buf(dev, (size_t)d.n_chunks * 4u);
        id<MTLBuffer> db = make_shared_buf(dev, raw_b);
        fill_mixed_corpus((uint8_t *)sb.contents, raw_b, 0x5A150000ull + c);

        uint64_t tot = 0ull;
        bm_codec_info info;
        memset(&info, 0, sizeof info);
        CHECK(bm_gpu_codec_lz4_compress(
                  eng, &d, (__bridge void *)sb, (__bridge void *)cb,
                  (__bridge void *)ob, (__bridge void *)lb, &tot, NULL,
                  &info) == BM_OK);
        CHECK(tot > 0ull);
        CHECK(info.bytes_in == d.raw_bytes);
        if (cases[c].cpu) {
            CHECK(info.gpu_ns == 0.0);
        } else {
            CHECK(info.gpu_ns > 0.0);
        }

        // Whatever the route chose, the chunks decode back to the input.
        memset(db.contents, 0, raw_b);
        CHECK(bm_gpu_codec_lz4_decompress(
                  eng, &d, (__bridge void *)cb, cap, (__bridge void *)ob,
                  (__bridge void *)lb, (__bridge void *)db, NULL, NULL) ==
              BM_OK);
        CHECK(memcmp(sb.contents, db.contents, raw_b) == 0);
    }
    bm_gpu_codec_free(eng);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc > 1 && strcmp(argv[1], "hw") == 0) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil);
            if (q != nil) {
                test_hw_parity_and_extreme_hetero(dev, q);
                test_hw_encode_canaries_and_chaining(dev, q);
                test_hw_private_matrix(dev, q);
                test_hw_lz4_auto_chunk_cut(dev, q);
                test_hw_tsan_stress(dev, q);
            }
        } else {
            test_validation();
            test_cpu_crc32c();
            test_cpu_blake3();
            test_cpu_lz4_interop_and_fuzz();
            test_cpu_columnar();
            test_cpu_tsan_stress();
        }
    }
    if (g_failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
