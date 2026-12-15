// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_CODEC_H
#define BAREMETAL_CODEC_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal data compression, columnar SIMD bit-packing,
// Delta-FOR, Parquet BYTE_STREAM_SPLIT, hardware Castagnoli CRC32C, and
// parallel BLAKE3-256 cryptographic hashing across 10-core ARM64 NEON /
// ARMv8.1 CRC32+PMULL CPU, runtime-compiled Metal GPU (MTLMathModeSafe), and
// unified-memory whole-machine execution.

#define BM_CODEC_MAX_THREADS 16u
#define BM_CODEC_BLAKE3_OUT_BYTES 32u
#define BM_CODEC_BLAKE3_CHUNK_BYTES 1024u
#define BM_CODEC_LZ4_MIN_CHUNK_BYTES 4096u
#define BM_CODEC_LZ4_DEFAULT_CHUNK_BYTES 65536u
#define BM_CODEC_LZ4_MAX_CHUNK_BYTES 262144u
#define BM_CODEC_BITPACK_BLOCK 128u
#define BM_CODEC_BITPACK_MAX_WIDTH 32u

// Execution placement for bm_gpu_codec.
typedef enum bm_codec_mode {
    BM_CODEC_AUTO = 0,
    BM_CODEC_GPU = 1,
    BM_CODEC_CPU = 2,
    BM_CODEC_HETERO = 3
} bm_codec_mode;

// Element width for Parquet BYTE_STREAM_SPLIT transposition.
typedef enum bm_codec_bss_dtype {
    BM_CODEC_BSS_F32 = 0, // 4 byte streams (float32 / uint32)
    BM_CODEC_BSS_F64 = 1  // 8 byte streams (float64 / uint64)
} bm_codec_bss_dtype;

// Per-call execution controls. Passing NULL selects defaults (threads = 0,
// flags = 0). threads == 0 uses all performance cores; values above
// BM_CODEC_MAX_THREADS return BM_ERR_RANGE.
typedef struct bm_codec_params {
    uint32_t threads;
    uint32_t flags;
} bm_codec_params;

// Optional diagnostics returned by synchronous bm_gpu_codec_* calls when
// info != NULL. Pass NULL on hot GPU paths to keep steady-state shared-event
// spin waits without timestamp readbacks.
typedef struct bm_codec_info {
    double gpu_ns;
    uint64_t bytes_in;
    uint64_t bytes_out;
} bm_codec_info;

// Framed descriptor for independent parallel chunked standard LZ4-raw streams.
// Every chunk is a 100% standard LZ4 raw block interoperable with standard
// LZ4 raw decoders and encoders.
typedef struct bm_codec_lz4_desc {
    uint64_t raw_bytes;
    uint32_t chunk_size;  // [BM_CODEC_LZ4_MIN_CHUNK_BYTES, MAX_CHUNK_BYTES]
    uint32_t n_chunks;    // ceil(raw_bytes / chunk_size), 0 when raw_bytes == 0
    uint32_t slot_stride; // 128B-aligned worst-case per-chunk output stride
    uint32_t flags;       // reserved, must be 0
} bm_codec_lz4_desc;

// 24-byte per-block metadata emitted by Delta + Frame-of-Reference encoding
// for each 128-element uint32_t block.
typedef struct bm_codec_dfor_block {
    uint64_t byte_offset; // byte offset into payload buffer
    uint32_t base;        // first element x[b * 128]
    uint32_t min_delta;   // minimum unsigned 32-bit delta in block
    uint32_t bit_width;   // packed width in [0, 32] (0 = constant-delta block)
    uint32_t elem_count;  // valid elements in block, [1, 128]
} bm_codec_dfor_block;

// Pure descriptor, sizing, and algebraic helpers.
bm_status bm_codec_params_check(const bm_codec_params *params);
uint32_t bm_codec_crc32c_combine(uint32_t crc1, uint32_t crc2, uint64_t len2);
uint32_t bm_codec_lz4_chunk_bound(uint32_t chunk_size);
uint32_t bm_codec_lz4_slot_stride(uint32_t chunk_size);
bm_status bm_codec_lz4_desc_init(uint64_t raw_bytes, uint32_t chunk_size,
                                 bm_codec_lz4_desc *out);
bm_status bm_codec_lz4_desc_check(const bm_codec_lz4_desc *desc);
uint64_t bm_codec_lz4_max_comp_bytes(const bm_codec_lz4_desc *desc);
uint64_t bm_codec_bitpack_bytes(uint64_t n_elems, uint32_t bit_width);
uint64_t bm_codec_delta_for_blocks(uint64_t n_elems);
uint64_t bm_codec_delta_for_max_payload_bytes(uint64_t n_elems);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core ARM64 NEON & ARMv8.1 CRC32+PMULL)
// ---------------------------------------------------------------------------

// Exact parallel Castagnoli CRC32C (polynomial 0x82F63B78 reflected, RFC 3720).
// Supports arbitrary unaligned byte lengths >= 0 and chained init_crc.
bm_status bm_cpu_codec_crc32c(const void *data, size_t n_bytes,
                              uint32_t init_crc, uint32_t *crc_out,
                              const bm_codec_params *params);

// Exact official BLAKE3-256 cryptographic hash over arbitrary byte lengths >= 0.
bm_status bm_cpu_codec_blake3(const void *data, size_t n_bytes,
                              uint8_t digest_out[BM_CODEC_BLAKE3_OUT_BYTES],
                              const bm_codec_params *params);

// Parallel chunked standard LZ4-raw compression. Writes each chunk c to
// comp_out + c * desc->slot_stride, records chunk_offsets[c] and
// chunk_comp_bytes[c], and optionally stores sum(chunk_comp_bytes) in
// *total_comp_bytes_out. Requires comp_cap >= bm_codec_lz4_max_comp_bytes(desc).
bm_status bm_cpu_codec_lz4_compress(const bm_codec_lz4_desc *desc,
                                    const void *src, void *comp_out,
                                    size_t comp_cap, uint64_t *chunk_offsets,
                                    uint32_t *chunk_comp_bytes,
                                    uint64_t *total_comp_bytes_out,
                                    const bm_codec_params *params);

// Parallel chunked standard LZ4-raw decompression with strict bounds checks on
// every token, back-reference offset, match length, and output byte. Accepts
// both slot-strided and tightly-packed chunk_offsets[]. Returns BM_ERR_ARG on
// any truncated, zero-offset, out-of-bounds, or mismatched chunk stream.
bm_status bm_cpu_codec_lz4_decompress(const bm_codec_lz4_desc *desc,
                                      const void *comp, size_t comp_bytes,
                                      const uint64_t *chunk_offsets,
                                      const uint32_t *chunk_comp_bytes,
                                      void *dst, size_t dst_cap,
                                      const bm_codec_params *params);

// Exact vertical 4-way 128-element block bit-packing for uint32_t values with
// bit_width in [1, 32]. Masks each input value to its low bit_width bits and
// writes exactly bm_codec_bitpack_bytes(n_elems, bit_width) bytes.
bm_status bm_cpu_codec_bitpack_encode(const uint32_t *src, uint64_t n_elems,
                                      uint32_t bit_width, void *packed_out,
                                      size_t packed_cap,
                                      const bm_codec_params *params);

// Exact inverse of bm_cpu_codec_bitpack_encode. Writes n_elems uint32_t values.
bm_status bm_cpu_codec_bitpack_decode(const void *packed, size_t packed_bytes,
                                      uint64_t n_elems, uint32_t bit_width,
                                      uint32_t *dst_out,
                                      const bm_codec_params *params);

// Lossless columnar Delta + Frame-of-Reference encode over uint32_t[n_elems].
// Emits bm_codec_delta_for_blocks(n_elems) metadata blocks in blocks_out and
// tightly packed payload bytes in payload_out (<= delta_for_max_payload_bytes).
bm_status bm_cpu_codec_delta_for_encode(const uint32_t *src, uint64_t n_elems,
                                        bm_codec_dfor_block *blocks_out,
                                        void *payload_out, size_t payload_cap,
                                        uint64_t *payload_bytes_out,
                                        const bm_codec_params *params);

// Exact inverse of bm_cpu_codec_delta_for_encode with full metadata validation.
bm_status bm_cpu_codec_delta_for_decode(const bm_codec_dfor_block *blocks,
                                        const void *payload,
                                        size_t payload_bytes, uint64_t n_elems,
                                        uint32_t *dst_out,
                                        const bm_codec_params *params);

// Exact Parquet BYTE_STREAM_SPLIT transposition (N x K -> K x N bytes) for
// FP32 (K = 4) and FP64 (K = 8). Rejects overlapping src and dst_out.
bm_status bm_cpu_codec_bss_encode(const void *src, uint64_t n_elems,
                                  bm_codec_bss_dtype dtype, void *dst_out,
                                  const bm_codec_params *params);

// Exact inverse Parquet BYTE_STREAM_SPLIT (K x N -> N x K bytes).
bm_status bm_cpu_codec_bss_decode(const void *src, uint64_t n_elems,
                                  bm_codec_bss_dtype dtype, void *dst_out,
                                  const bm_codec_params *params);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core CPU) Codec Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_codec bm_gpu_codec;

// Creates a thread-safe Metal GPU / whole-machine codec context. Either or both
// of device and queue may be NULL; passing both requires queue.device == device.
// Compiles Metal shaders at runtime under MTLMathModeSafe into a per-device
// cached MTLLibrary.
bm_status bm_gpu_codec_create(void *device, void *queue, bm_codec_mode mode,
                              bm_gpu_codec **out, char *message,
                              size_t message_size);

// Releases all resources owned by ctx. NULL is a no-op.
void bm_gpu_codec_free(bm_gpu_codec *ctx);

// Overrides the GPU work fraction in (0, 1] for BM_CODEC_HETERO splits, or
// restores adaptive calibration when gpu_frac <= 0.0f.
bm_status bm_gpu_codec_set_split(bm_gpu_codec *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with element-aligned
// byte offsets (4-byte aligned for uint32/float32, 8-byte aligned for
// uint64/float64/bm_codec_dfor_block, 1-byte aligned for byte streams). Recycle
// temporary scratch via a per-slot MTLSharedEvent pool with zero completion
// handlers.
//
// Documented output byte lengths (for canary / range verification):
//   - crc32c_encode:           4 bytes at crc_out_off (uint32_t)
//   - blake3_encode:          32 bytes at digest_out_off (uint8_t[32])
//   - lz4_compress_encode:    bm_codec_lz4_max_comp_bytes(desc) at comp_off,
//                             n_chunks * 8 at offsets_off,
//                             n_chunks * 4 at comp_bytes_off
//   - lz4_decompress_encode:  desc->raw_bytes at dst_off,
//                             4 bytes at err_out_off if err_out_buf != NULL
//   - bitpack_encode_encode:  bm_codec_bitpack_bytes(n_elems, bit_width)
//   - bitpack_decode_encode:  n_elems * 4 bytes
//   - delta_for_encode_encode: n_blocks * 24 at blocks_off,
//                              up to delta_for_max_payload_bytes at payload_off,
//                              8 bytes at payload_bytes_off if non-NULL
//   - delta_for_decode_encode: n_elems * 4 at dst_off,
//                              4 bytes at err_out_off if err_out_buf != NULL
//   - bss_{encode,decode}_encode: n_elems * (4 or 8) bytes at dst_off
bm_status bm_gpu_codec_crc32c_encode(bm_gpu_codec *ctx, void *cb,
                                     void *data_buf, size_t data_off,
                                     size_t n_bytes, uint32_t init_crc,
                                     void *crc_out_buf, size_t crc_out_off);

bm_status bm_gpu_codec_blake3_encode(bm_gpu_codec *ctx, void *cb,
                                     void *data_buf, size_t data_off,
                                     size_t n_bytes, void *digest_out_buf,
                                     size_t digest_out_off);

bm_status bm_gpu_codec_lz4_compress_encode(
    bm_gpu_codec *ctx, void *cb, const bm_codec_lz4_desc *desc, void *src_buf,
    size_t src_off, void *comp_buf, size_t comp_off, void *offsets_buf,
    size_t offsets_off, void *comp_bytes_buf, size_t comp_bytes_off);

bm_status bm_gpu_codec_lz4_decompress_encode(
    bm_gpu_codec *ctx, void *cb, const bm_codec_lz4_desc *desc, void *comp_buf,
    size_t comp_off, size_t comp_bytes, void *offsets_buf, size_t offsets_off,
    void *comp_bytes_buf, size_t comp_bytes_off, void *dst_buf, size_t dst_off,
    void *err_out_buf, size_t err_out_off);

bm_status bm_gpu_codec_bitpack_encode_encode(
    bm_gpu_codec *ctx, void *cb, void *src_buf, size_t src_off,
    uint64_t n_elems, uint32_t bit_width, void *packed_buf, size_t packed_off);

bm_status bm_gpu_codec_bitpack_decode_encode(
    bm_gpu_codec *ctx, void *cb, void *packed_buf, size_t packed_off,
    uint64_t n_elems, uint32_t bit_width, void *dst_buf, size_t dst_off);

bm_status bm_gpu_codec_delta_for_encode_encode(
    bm_gpu_codec *ctx, void *cb, void *src_buf, size_t src_off,
    uint64_t n_elems, void *blocks_buf, size_t blocks_off, void *payload_buf,
    size_t payload_off, void *payload_bytes_buf, size_t payload_bytes_off);

bm_status bm_gpu_codec_delta_for_decode_encode(
    bm_gpu_codec *ctx, void *cb, void *blocks_buf, size_t blocks_off,
    void *payload_buf, size_t payload_off, size_t payload_bytes,
    uint64_t n_elems, void *dst_buf, size_t dst_off, void *err_out_buf,
    size_t err_out_off);

bm_status bm_gpu_codec_bss_encode_encode(bm_gpu_codec *ctx, void *cb,
                                         void *src_buf, size_t src_off,
                                         uint64_t n_elems,
                                         bm_codec_bss_dtype dtype,
                                         void *dst_buf, size_t dst_off);

bm_status bm_gpu_codec_bss_decode_encode(bm_gpu_codec *ctx, void *cb,
                                         void *src_buf, size_t src_off,
                                         uint64_t n_elems,
                                         bm_codec_bss_dtype dtype,
                                         void *dst_buf, size_t dst_off);

// Synchronous operations honoring ctx's configured bm_codec_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active buffer
// slot under BM_CODEC_CPU and BM_CODEC_HETERO with BM_ERR_ARG; support
// MTLStorageModePrivate cleanly under BM_CODEC_GPU and BM_CODEC_AUTO (routing
// to GPU). Thread-safe across concurrent callers sharing ctx.
bm_status bm_gpu_codec_crc32c(bm_gpu_codec *ctx, void *data_buf, size_t n_bytes,
                              uint32_t init_crc, uint32_t *crc_out,
                              const bm_codec_params *params,
                              bm_codec_info *info);

bm_status bm_gpu_codec_blake3(bm_gpu_codec *ctx, void *data_buf, size_t n_bytes,
                              uint8_t digest_out[BM_CODEC_BLAKE3_OUT_BYTES],
                              const bm_codec_params *params,
                              bm_codec_info *info);

bm_status bm_gpu_codec_lz4_compress(bm_gpu_codec *ctx,
                                    const bm_codec_lz4_desc *desc,
                                    void *src_buf, void *comp_buf,
                                    void *offsets_buf, void *comp_bytes_buf,
                                    uint64_t *total_comp_bytes_out,
                                    const bm_codec_params *params,
                                    bm_codec_info *info);

bm_status bm_gpu_codec_lz4_decompress(bm_gpu_codec *ctx,
                                      const bm_codec_lz4_desc *desc,
                                      void *comp_buf, size_t comp_bytes,
                                      void *offsets_buf, void *comp_bytes_buf,
                                      void *dst_buf,
                                      const bm_codec_params *params,
                                      bm_codec_info *info);

bm_status bm_gpu_codec_bitpack_encode(bm_gpu_codec *ctx, void *src_buf,
                                      uint64_t n_elems, uint32_t bit_width,
                                      void *packed_buf,
                                      const bm_codec_params *params,
                                      bm_codec_info *info);

bm_status bm_gpu_codec_bitpack_decode(bm_gpu_codec *ctx, void *packed_buf,
                                      uint64_t n_elems, uint32_t bit_width,
                                      void *dst_buf,
                                      const bm_codec_params *params,
                                      bm_codec_info *info);

bm_status bm_gpu_codec_delta_for_encode(bm_gpu_codec *ctx, void *src_buf,
                                        uint64_t n_elems, void *blocks_buf,
                                        void *payload_buf,
                                        uint64_t *payload_bytes_out,
                                        const bm_codec_params *params,
                                        bm_codec_info *info);

bm_status bm_gpu_codec_delta_for_decode(bm_gpu_codec *ctx, void *blocks_buf,
                                        void *payload_buf, size_t payload_bytes,
                                        uint64_t n_elems, void *dst_buf,
                                        const bm_codec_params *params,
                                        bm_codec_info *info);

bm_status bm_gpu_codec_bss_encode(bm_gpu_codec *ctx, void *src_buf,
                                  uint64_t n_elems, bm_codec_bss_dtype dtype,
                                  void *dst_buf, const bm_codec_params *params,
                                  bm_codec_info *info);

bm_status bm_gpu_codec_bss_decode(bm_gpu_codec *ctx, void *src_buf,
                                  uint64_t n_elems, bm_codec_bss_dtype dtype,
                                  void *dst_buf, const bm_codec_params *params,
                                  bm_codec_info *info);

#ifdef __cplusplus
}
#endif

#endif
