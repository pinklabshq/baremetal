// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/spec_decode.h>
#include <baremetal/timing.h>

#define BM_SPEC_SPIN_NS 2000000ull
#define BM_SPEC_TIMEOUT_MS 60000
#define BM_SPEC_ARGMAX_MAX_BLOCKS 256u
#define BM_SPEC_ARGMAX_TG 256u
#define BM_SPEC_PAGED_MAX_SEQ_Q 16u

typedef struct spec_init_params {
    uint32_t cur_token;
    uint32_t draft_sync_token;
    uint32_t draft_needs_sync;
    uint32_t pos;
    uint32_t target_sl0;
} spec_init_params;

typedef struct spec_adv_params {
    uint32_t slot_idx;
    uint32_t next_draft_sl;
} spec_adv_params;

typedef struct spec_argmax_params {
    uint32_t vocab_size;
    uint32_t num_blocks;
    uint32_t num_rows;
} spec_argmax_params;

typedef struct spec_verify_params {
    uint32_t eff_gamma;
    uint32_t pos;
    uint32_t update_paged_sl;
    uint32_t update_draft_sl;
} spec_verify_params;

typedef struct spec_chunk_params {
    uint32_t offset;
    uint32_t count;
    uint32_t seq_len;
} spec_chunk_params;

typedef struct spec_gpu_result {
    uint32_t n_accepted;
    uint32_t n_emitted;
    uint32_t draft_needs_sync;
    uint32_t draft_sync_tok;
    uint32_t emitted_tokens[BM_SPEC_MAX_GAMMA + 1u];
} spec_gpu_result;

_Static_assert(sizeof(spec_gpu_result) < 96u,
               "spec_gpu_result must stay under 96 bytes");

struct bm_spec_decode_w4a16 {
    bm_spec_decode_w4a16_desc desc;
    uint32_t min_max_seq;
    _Atomic int gpu_chain;

    pthread_mutex_t lock;
    int lock_init;

    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal_val;

    bm_llm_w4a16 *draft;
    bm_llm_w4a16 *target;

    id<MTLComputePipelineState> p_init_step;
    id<MTLComputePipelineState> p_draft_advance;
    id<MTLComputePipelineState> p_split17_prep;
    id<MTLComputePipelineState> p_set_u32;
    id<MTLComputePipelineState> p_prep_chunk;
    id<MTLComputePipelineState> p_argmax_s1;
    id<MTLComputePipelineState> p_argmax_s2;
    id<MTLComputePipelineState> p_greedy_verify;

    // Permanent GPU scratch (private token/seq_len/argmax/logits + <96B result)
    id<MTLBuffer> sc_draft_tok;
    id<MTLBuffer> sc_verify_tok;
    id<MTLBuffer> sc_draft_sl;
    id<MTLBuffer> sc_target_sl;
    id<MTLBuffer> sc_draft_argmax;
    id<MTLBuffer> sc_dummy_argmax;
    id<MTLBuffer> sc_target_argmax;
    id<MTLBuffer> sc_argmax_v;
    id<MTLBuffer> sc_argmax_i;
    id<MTLBuffer> sc_target_logits_priv;
    id<MTLBuffer> sc_logits_row16;
    id<MTLBuffer> sc_result;
    id<MTLBuffer> sc_argmax_shared;
    id<MTLBuffer> sc_dummy_u32;

    // On-demand shared buffers for stochastic sampling and paged prompt prefill
    id<MTLBuffer> sc_draft_row_shared;
    id<MTLBuffer> sc_draft_logits_shared;
    id<MTLBuffer> sc_target_logits_shared;
    id<MTLBuffer> sc_prompt_tok;
    uint32_t prompt_tok_cap;
};

static const char spec_msl[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct spec_init_params {\n"
    "    uint cur_token;\n"
    "    uint draft_sync_token;\n"
    "    uint draft_needs_sync;\n"
    "    uint pos;\n"
    "    uint target_sl0;\n"
    "};\n"
    "\n"
    "struct spec_adv_params {\n"
    "    uint slot_idx;\n"
    "    uint next_draft_sl;\n"
    "};\n"
    "\n"
    "struct spec_argmax_params {\n"
    "    uint vocab_size;\n"
    "    uint num_blocks;\n"
    "    uint num_rows;\n"
    "};\n"
    "\n"
    "struct spec_verify_params {\n"
    "    uint eff_gamma;\n"
    "    uint pos;\n"
    "    uint update_paged_sl;\n"
    "    uint update_draft_sl;\n"
    "};\n"
    "\n"
    "struct spec_chunk_params {\n"
    "    uint offset;\n"
    "    uint count;\n"
    "    uint seq_len;\n"
    "};\n"
    "\n"
    "struct spec_gpu_result {\n"
    "    uint n_accepted;\n"
    "    uint n_emitted;\n"
    "    uint draft_needs_sync;\n"
    "    uint draft_sync_tok;\n"
    "    uint emitted_tokens[17];\n"
    "};\n"
    "\n"
    "kernel void spec_init_step(\n"
    "    device uint *draft_tok [[buffer(0)]],\n"
    "    device uint *verify_tok [[buffer(1)]],\n"
    "    device uint *draft_sl [[buffer(2)]],\n"
    "    device uint *target_sl [[buffer(3)]],\n"
    "    constant spec_init_params &p [[buffer(4)]])\n"
    "{\n"
    "    if (p.draft_needs_sync != 0u) {\n"
    "        draft_tok[0] = p.draft_sync_token;\n"
    "        draft_tok[1] = p.cur_token;\n"
    "    } else {\n"
    "        draft_tok[0] = p.cur_token;\n"
    "    }\n"
    "    verify_tok[0] = p.cur_token;\n"
    "    draft_sl[0] = p.pos + 1u;\n"
    "    target_sl[0] = p.target_sl0;\n"
    "}\n"
    "\n"
    "kernel void spec_draft_advance(\n"
    "    device const uint *draft_argmax [[buffer(0)]],\n"
    "    device uint *draft_tok [[buffer(1)]],\n"
    "    device uint *verify_tok [[buffer(2)]],\n"
    "    device uint *draft_sl [[buffer(3)]],\n"
    "    constant spec_adv_params &p [[buffer(4)]])\n"
    "{\n"
    "    uint d = draft_argmax[0];\n"
    "    verify_tok[p.slot_idx] = d;\n"
    "    draft_tok[0] = d;\n"
    "    draft_sl[0] = p.next_draft_sl;\n"
    "}\n"
    "\n"
    "kernel void spec_split17_prep(\n"
    "    device const uint *verify_tok [[buffer(0)]],\n"
    "    device uint *draft_tok [[buffer(1)]],\n"
    "    device uint *target_sl [[buffer(2)]],\n"
    "    constant uint &next_sl [[buffer(3)]])\n"
    "{\n"
    "    draft_tok[0] = verify_tok[16];\n"
    "    target_sl[0] = next_sl;\n"
    "}\n"
    "\n"
    "kernel void spec_set_u32(\n"
    "    device uint *dst [[buffer(0)]],\n"
    "    constant uint &val [[buffer(1)]])\n"
    "{\n"
    "    dst[0] = val;\n"
    "}\n"
    "\n"
    "kernel void spec_prep_chunk(\n"
    "    device const uint *src [[buffer(0)]],\n"
    "    device uint *dst [[buffer(1)]],\n"
    "    device uint *sl [[buffer(2)]],\n"
    "    constant spec_chunk_params &p [[buffer(3)]])\n"
    "{\n"
    "    for (uint i = 0u; i < p.count; i++) {\n"
    "        dst[i] = src[p.offset + i];\n"
    "    }\n"
    "    sl[0] = p.seq_len;\n"
    "}\n"
    "\n"
    "static inline bool spec_argmax_better(float ov, uint oi, float bv, uint bi)\n"
    "{\n"
    "    if (oi == 0xFFFFFFFFu) {\n"
    "        return false;\n"
    "    }\n"
    "    if (bi == 0xFFFFFFFFu) {\n"
    "        return true;\n"
    "    }\n"
    "    return (ov > bv) || (ov == bv && oi < bi);\n"
    "}\n"
    "\n"
    "kernel void spec_argmax_s1(\n"
    "    device const half *logits [[buffer(0)]],\n"
    "    device float *part_v [[buffer(1)]],\n"
    "    device uint *part_i [[buffer(2)]],\n"
    "    device uint *out_idx [[buffer(3)]],\n"
    "    constant spec_argmax_params &p [[buffer(4)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort simd_id [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint row = tgid.y;\n"
    "    uint blk = tgid.x;\n"
    "    if (row >= p.num_rows || blk >= p.num_blocks) {\n"
    "        return;\n"
    "    }\n"
    "    ulong row_off = ulong(row) * ulong(p.vocab_size);\n"
    "    float best_v = -INFINITY;\n"
    "    uint best_i = 0xFFFFFFFFu;\n"
    "    uint stride = p.num_blocks * 256u;\n"
    "    for (uint i = blk * 256u + uint(tid); i < p.vocab_size; i += stride) {\n"
    "        float v = float(logits[row_off + ulong(i)]);\n"
    "        if (!isnan(v) && spec_argmax_better(v, i, best_v, best_i)) {\n"
    "            best_v = v;\n"
    "            best_i = i;\n"
    "        }\n"
    "    }\n"
    "    for (ushort d = 16u; d > 0u; d >>= 1) {\n"
    "        float ov = simd_shuffle_down(best_v, d);\n"
    "        uint oi = simd_shuffle_down(best_i, d);\n"
    "        if (spec_argmax_better(ov, oi, best_v, best_i)) {\n"
    "            best_v = ov;\n"
    "            best_i = oi;\n"
    "        }\n"
    "    }\n"
    "    threadgroup float sg_v[8];\n"
    "    threadgroup uint sg_i[8];\n"
    "    if (simd_id == 0u) {\n"
    "        sg_v[sg] = best_v;\n"
    "        sg_i[sg] = best_i;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0u) {\n"
    "        best_v = (simd_id < 8u) ? sg_v[simd_id] : -INFINITY;\n"
    "        best_i = (simd_id < 8u) ? sg_i[simd_id] : 0xFFFFFFFFu;\n"
    "        for (ushort d = 4u; d > 0u; d >>= 1) {\n"
    "            float ov = simd_shuffle_down(best_v, d);\n"
    "            uint oi = simd_shuffle_down(best_i, d);\n"
    "            if (spec_argmax_better(ov, oi, best_v, best_i)) {\n"
    "                best_v = ov;\n"
    "                best_i = oi;\n"
    "            }\n"
    "        }\n"
    "        if (simd_id == 0u) {\n"
    "            if (p.num_blocks == 1u) {\n"
    "                out_idx[row] = (best_i == 0xFFFFFFFFu) ? 0u : best_i;\n"
    "            } else {\n"
    "                ulong slot = ulong(row) * ulong(p.num_blocks) + ulong(blk);\n"
    "                part_v[slot] = best_v;\n"
    "                part_i[slot] = best_i;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void spec_argmax_s2(\n"
    "    device const float *part_v [[buffer(0)]],\n"
    "    device const uint *part_i [[buffer(1)]],\n"
    "    device uint *out_idx [[buffer(2)]],\n"
    "    constant spec_argmax_params &p [[buffer(3)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort simd_id [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint row = tgid.y;\n"
    "    if (row >= p.num_rows) {\n"
    "        return;\n"
    "    }\n"
    "    ulong base = ulong(row) * ulong(p.num_blocks);\n"
    "    float best_v = (uint(tid) < p.num_blocks) ? part_v[base + uint(tid)] : -INFINITY;\n"
    "    uint best_i = (uint(tid) < p.num_blocks) ? part_i[base + uint(tid)] : 0xFFFFFFFFu;\n"
    "    for (ushort d = 16u; d > 0u; d >>= 1) {\n"
    "        float ov = simd_shuffle_down(best_v, d);\n"
    "        uint oi = simd_shuffle_down(best_i, d);\n"
    "        if (spec_argmax_better(ov, oi, best_v, best_i)) {\n"
    "            best_v = ov;\n"
    "            best_i = oi;\n"
    "        }\n"
    "    }\n"
    "    threadgroup float sg_v[8];\n"
    "    threadgroup uint sg_i[8];\n"
    "    if (simd_id == 0u) {\n"
    "        sg_v[sg] = best_v;\n"
    "        sg_i[sg] = best_i;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0u) {\n"
    "        best_v = (simd_id < 8u) ? sg_v[simd_id] : -INFINITY;\n"
    "        best_i = (simd_id < 8u) ? sg_i[simd_id] : 0xFFFFFFFFu;\n"
    "        for (ushort d = 4u; d > 0u; d >>= 1) {\n"
    "            float ov = simd_shuffle_down(best_v, d);\n"
    "            uint oi = simd_shuffle_down(best_i, d);\n"
    "            if (spec_argmax_better(ov, oi, best_v, best_i)) {\n"
    "                best_v = ov;\n"
    "                best_i = oi;\n"
    "            }\n"
    "        }\n"
    "        if (simd_id == 0u) {\n"
    "            out_idx[row] = (best_i == 0xFFFFFFFFu) ? 0u : best_i;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void spec_greedy_verify(\n"
    "    device const uint *verify_tok [[buffer(0)]],\n"
    "    device const uint *target_argmax [[buffer(1)]],\n"
    "    device spec_gpu_result *res [[buffer(2)]],\n"
    "    device uint *caller_draft_sl [[buffer(3)]],\n"
    "    device uint *caller_target_sl [[buffer(4)]],\n"
    "    constant spec_verify_params &p [[buffer(5)]])\n"
    "{\n"
    "    uint k = 0u;\n"
    "    for (; k < p.eff_gamma; k++) {\n"
    "        uint d = verify_tok[k + 1u];\n"
    "        uint t = target_argmax[k];\n"
    "        if (t == d) {\n"
    "            res->emitted_tokens[k] = d;\n"
    "        } else {\n"
    "            res->emitted_tokens[k] = t;\n"
    "            break;\n"
    "        }\n"
    "    }\n"
    "    if (k == p.eff_gamma) {\n"
    "        res->emitted_tokens[p.eff_gamma] = target_argmax[p.eff_gamma];\n"
    "        res->n_accepted = p.eff_gamma;\n"
    "        res->n_emitted = p.eff_gamma + 1u;\n"
    "        res->draft_needs_sync = (p.eff_gamma > 0u) ? 1u : 0u;\n"
    "        res->draft_sync_tok = (p.eff_gamma > 0u) ? verify_tok[p.eff_gamma] : 0u;\n"
    "    } else {\n"
    "        res->n_accepted = k;\n"
    "        res->n_emitted = k + 1u;\n"
    "        res->draft_needs_sync = 0u;\n"
    "        res->draft_sync_tok = 0u;\n"
    "    }\n"
    "    if (p.update_paged_sl != 0u) {\n"
    "        uint next_pos = p.pos + res->n_emitted;\n"
    "        caller_target_sl[0] = next_pos;\n"
    "        if (p.update_draft_sl != 0u) {\n"
    "            caller_draft_sl[0] =\n"
    "                (res->draft_needs_sync != 0u) ? (next_pos - 1u) : next_pos;\n"
    "        }\n"
    "    }\n"
    "}\n";

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static int mul_sz_ovf(size_t a, size_t b, size_t *out)
{
    return __builtin_mul_overflow(a, b, out);
}

static inline float f16_to_f32(uint16_t b)
{
    _Float16 h;
    memcpy(&h, &b, 2);
    return (float)h;
}

static inline int f16_is_finite(uint16_t b)
{
    return (b & 0x7C00u) != 0x7C00u;
}

static inline uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static inline double rng_uniform01(uint64_t *s)
{
    uint64_t r = splitmix64(s);
    return (double)(r >> 11) * (1.0 / 9007199254740992.0);
}

static int valid_sample_params(const bm_llm_sample_params *p)
{
    if (p == NULL) {
        return 1;
    }
    if (!isfinite(p->temperature) || p->temperature < 0.0f) {
        return 0;
    }
    if (p->temperature == 0.0f) {
        if (p->top_p != 0.0f &&
            (!isfinite(p->top_p) || p->top_p < 0.0f || p->top_p > 1.0f)) {
            return 0;
        }
        return 1;
    }
    if (!isfinite(p->top_p) || p->top_p <= 0.0f || p->top_p > 1.0f) {
        return 0;
    }
    return 1;
}

static int valid_llm_mode(bm_llm_mode mode)
{
    return mode == BM_LLM_AUTO || mode == BM_LLM_GPU || mode == BM_LLM_HETERO;
}

static int buf_ok(void *ptr, size_t need)
{
    if (ptr == NULL) {
        return 0;
    }
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)ptr;
    return b.length >= need;
}

bm_status bm_spec_decode_w4a16_desc_check(const bm_spec_decode_w4a16_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_llm_w4a16_desc_check(&desc->draft);
    if (st != BM_OK) {
        return st;
    }
    st = bm_llm_w4a16_desc_check(&desc->target);
    if (st != BM_OK) {
        return st;
    }
    if (desc->draft.vocab_size != desc->target.vocab_size) {
        return BM_ERR_ARG;
    }
    if (desc->max_gamma == 0u || desc->max_gamma > BM_SPEC_MAX_GAMMA) {
        return BM_ERR_ARG;
    }
    if (desc->initial_gamma == 0u || desc->initial_gamma > desc->max_gamma) {
        return BM_ERR_ARG;
    }
    if (desc->adaptive_gamma != 0 && desc->adaptive_gamma != 1) {
        return BM_ERR_ARG;
    }
    size_t lg_b = 0u;
    if (mul_sz_ovf((size_t)(desc->max_gamma + 1u), (size_t)desc->target.vocab_size,
                   &lg_b) ||
        mul_sz_ovf(lg_b, 2u, &lg_b)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_spec_decode_w4a16_create(void *device, void *queue,
                                      const bm_spec_decode_w4a16_desc *desc,
                                      bm_spec_decode_w4a16 **out, char *message,
                                      size_t message_size)
{
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    *out = NULL;
    bm_status st = bm_spec_decode_w4a16_desc_check(desc);
    if (st != BM_OK) {
        set_msg(message, message_size,
                "invalid speculative decoding descriptor");
        return st;
    }

    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev == nil && q != nil) {
            dev = q.device;
        }
        if (dev == nil) {
            dev = MTLCreateSystemDefaultDevice();
        }
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
        if (q != nil && q.device != dev) {
            set_msg(message, message_size, "queue device mismatch");
            return BM_ERR_ARG;
        }
        if (q == nil) {
            q = [dev newCommandQueue];
            if (q == nil) {
                set_msg(message, message_size, "cannot create command queue");
                return BM_ERR_METAL;
            }
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        if (ev == nil) {
            set_msg(message, message_size, "cannot create shared event");
            return BM_ERR_METAL;
        }

        bm_spec_decode_w4a16 *spec = calloc(1, sizeof *spec);
        if (spec == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        if (pthread_mutex_init(&spec->lock, NULL) != 0) {
            free(spec);
            set_msg(message, message_size, "cannot initialize mutex");
            return BM_ERR_MEMORY;
        }
        spec->lock_init = 1;
        spec->desc = *desc;
        spec->min_max_seq =
            (desc->draft.layer.max_seq_len < desc->target.layer.max_seq_len)
                ? desc->draft.layer.max_seq_len
                : desc->target.layer.max_seq_len;
        atomic_init(&spec->gpu_chain, 1);
        spec->device = dev;
        spec->queue = q;
        spec->event = ev;

        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        NSError *err = nil;
        id<MTLLibrary> lib = [dev
            newLibraryWithSource:[NSString stringWithUTF8String:spec_msl]
                         options:opts
                           error:&err];
        if (lib == nil) {
            set_msg(message, message_size,
                    err ? err.localizedDescription.UTF8String
                        : "failed to compile speculative decode Metal kernels");
            bm_spec_decode_w4a16_free(spec);
            return BM_ERR_METAL;
        }

        struct {
            NSString *name;
            id<MTLComputePipelineState> __strong *slot;
        } targets[8] = {
            {@"spec_init_step", &spec->p_init_step},
            {@"spec_draft_advance", &spec->p_draft_advance},
            {@"spec_split17_prep", &spec->p_split17_prep},
            {@"spec_set_u32", &spec->p_set_u32},
            {@"spec_prep_chunk", &spec->p_prep_chunk},
            {@"spec_argmax_s1", &spec->p_argmax_s1},
            {@"spec_argmax_s2", &spec->p_argmax_s2},
            {@"spec_greedy_verify", &spec->p_greedy_verify},
        };
        for (int i = 0; i < 8; i++) {
            id<MTLFunction> fn = [lib newFunctionWithName:targets[i].name];
            if (fn == nil) {
                set_msg(message, message_size,
                        "missing speculative decode Metal function");
                bm_spec_decode_w4a16_free(spec);
                return BM_ERR_METAL;
            }
            *targets[i].slot = [dev newComputePipelineStateWithFunction:fn
                                                                  error:&err];
            if (*targets[i].slot == nil) {
                set_msg(message, message_size,
                        err ? err.localizedDescription.UTF8String
                            : "failed to create speculative decode pipeline");
                bm_spec_decode_w4a16_free(spec);
                return BM_ERR_METAL;
            }
        }

        const uint32_t max_rows = desc->max_gamma + 1u;
        const size_t logits_bytes =
            (size_t)max_rows * (size_t)desc->target.vocab_size * 2u;
        const size_t row_bytes = (size_t)desc->target.vocab_size * 2u;
        const size_t part_v_bytes =
            (size_t)max_rows * BM_SPEC_ARGMAX_MAX_BLOCKS * sizeof(float);
        const size_t part_i_bytes =
            (size_t)max_rows * BM_SPEC_ARGMAX_MAX_BLOCKS * sizeof(uint32_t);

        spec->sc_draft_tok =
            [dev newBufferWithLength:16u options:MTLResourceStorageModePrivate];
        spec->sc_verify_tok =
            [dev newBufferWithLength:(size_t)(BM_SPEC_MAX_GAMMA + 1u) *
                                     sizeof(uint32_t)
                             options:MTLResourceStorageModePrivate];
        spec->sc_draft_sl =
            [dev newBufferWithLength:16u options:MTLResourceStorageModePrivate];
        spec->sc_target_sl =
            [dev newBufferWithLength:16u options:MTLResourceStorageModePrivate];
        spec->sc_draft_argmax =
            [dev newBufferWithLength:16u options:MTLResourceStorageModePrivate];
        spec->sc_dummy_argmax =
            [dev newBufferWithLength:16u options:MTLResourceStorageModePrivate];
        spec->sc_target_argmax =
            [dev newBufferWithLength:(size_t)(BM_SPEC_MAX_GAMMA + 1u) *
                                     sizeof(uint32_t)
                             options:MTLResourceStorageModePrivate];
        spec->sc_argmax_v =
            [dev newBufferWithLength:part_v_bytes
                             options:MTLResourceStorageModePrivate];
        spec->sc_argmax_i =
            [dev newBufferWithLength:part_i_bytes
                             options:MTLResourceStorageModePrivate];
        spec->sc_target_logits_priv =
            [dev newBufferWithLength:logits_bytes
                             options:MTLResourceStorageModePrivate];
        spec->sc_logits_row16 =
            [dev newBufferWithLength:row_bytes
                             options:MTLResourceStorageModePrivate];
        spec->sc_result =
            [dev newBufferWithLength:sizeof(spec_gpu_result)
                             options:MTLResourceStorageModeShared];
        spec->sc_argmax_shared =
            [dev newBufferWithLength:16u options:MTLResourceStorageModeShared];
        spec->sc_dummy_u32 =
            [dev newBufferWithLength:16u options:MTLResourceStorageModePrivate];

        if (!spec->sc_draft_tok || !spec->sc_verify_tok || !spec->sc_draft_sl ||
            !spec->sc_target_sl || !spec->sc_draft_argmax ||
            !spec->sc_dummy_argmax || !spec->sc_target_argmax ||
            !spec->sc_argmax_v || !spec->sc_argmax_i ||
            !spec->sc_target_logits_priv || !spec->sc_logits_row16 ||
            !spec->sc_result || !spec->sc_argmax_shared ||
            !spec->sc_dummy_u32) {
            set_msg(message, message_size,
                    "cannot allocate speculative decode scratch buffers");
            bm_spec_decode_w4a16_free(spec);
            return BM_ERR_MEMORY;
        }
        memset(spec->sc_result.contents, 0, sizeof(spec_gpu_result));
        memset(spec->sc_argmax_shared.contents, 0, 16u);

        st = bm_llm_w4a16_create((__bridge void *)dev, (__bridge void *)q,
                                 &desc->draft, &spec->draft, message,
                                 message_size);
        if (st == BM_OK) {
            st = bm_llm_w4a16_create((__bridge void *)dev, (__bridge void *)q,
                                     &desc->target, &spec->target, message,
                                     message_size);
        }
        if (st != BM_OK) {
            bm_spec_decode_w4a16_free(spec);
            return st;
        }
        *out = spec;
    }
    return BM_OK;
}

void bm_spec_decode_w4a16_free(bm_spec_decode_w4a16 *spec)
{
    if (spec == NULL) {
        return;
    }
    bm_llm_w4a16_free(spec->draft);
    bm_llm_w4a16_free(spec->target);

    spec->p_init_step = nil;
    spec->p_draft_advance = nil;
    spec->p_split17_prep = nil;
    spec->p_set_u32 = nil;
    spec->p_prep_chunk = nil;
    spec->p_argmax_s1 = nil;
    spec->p_argmax_s2 = nil;
    spec->p_greedy_verify = nil;

    spec->sc_draft_tok = nil;
    spec->sc_verify_tok = nil;
    spec->sc_draft_sl = nil;
    spec->sc_target_sl = nil;
    spec->sc_draft_argmax = nil;
    spec->sc_dummy_argmax = nil;
    spec->sc_target_argmax = nil;
    spec->sc_argmax_v = nil;
    spec->sc_argmax_i = nil;
    spec->sc_target_logits_priv = nil;
    spec->sc_logits_row16 = nil;
    spec->sc_result = nil;
    spec->sc_argmax_shared = nil;
    spec->sc_dummy_u32 = nil;
    spec->sc_draft_row_shared = nil;
    spec->sc_draft_logits_shared = nil;
    spec->sc_target_logits_shared = nil;
    spec->sc_prompt_tok = nil;
    spec->event = nil;
    spec->queue = nil;
    spec->device = nil;

    if (spec->lock_init) {
        pthread_mutex_destroy(&spec->lock);
    }
    free(spec);
}

bm_status bm_spec_decode_w4a16_set_gpu_chain(bm_spec_decode_w4a16 *spec,
                                             int enabled)
{
    if (spec == NULL || (enabled != 0 && enabled != 1)) {
        return BM_ERR_ARG;
    }
    atomic_store_explicit(&spec->gpu_chain, enabled, memory_order_release);
    return BM_OK;
}

int bm_spec_decode_w4a16_get_gpu_chain(const bm_spec_decode_w4a16 *spec)
{
    if (spec == NULL) {
        return 0;
    }
    return atomic_load_explicit(&spec->gpu_chain, memory_order_acquire);
}

static bm_status ensure_stochastic_scratch(bm_spec_decode_w4a16 *spec)
{
    if (spec->sc_draft_row_shared != nil &&
        spec->sc_draft_logits_shared != nil &&
        spec->sc_target_logits_shared != nil) {
        return BM_OK;
    }
    const size_t v = spec->desc.target.vocab_size;
    const size_t row_b = v * 2u;
    const size_t d_b = (size_t)spec->desc.max_gamma * row_b;
    const size_t t_b = (size_t)(spec->desc.max_gamma + 1u) * row_b;

    id<MTLBuffer> dr =
        [spec->device newBufferWithLength:row_b
                                  options:MTLResourceStorageModeShared];
    id<MTLBuffer> dl =
        [spec->device newBufferWithLength:d_b
                                  options:MTLResourceStorageModeShared];
    id<MTLBuffer> tl =
        [spec->device newBufferWithLength:t_b
                                  options:MTLResourceStorageModeShared];
    if (dr == nil || dl == nil || tl == nil) {
        return BM_ERR_MEMORY;
    }
    spec->sc_draft_row_shared = dr;
    spec->sc_draft_logits_shared = dl;
    spec->sc_target_logits_shared = tl;
    return BM_OK;
}

static bm_status ensure_prompt_buf(bm_spec_decode_w4a16 *spec,
                                   uint32_t prompt_len)
{
    if (prompt_len <= spec->prompt_tok_cap && spec->sc_prompt_tok != nil) {
        return BM_OK;
    }
    size_t bytes = 0u;
    if (mul_sz_ovf((size_t)prompt_len, sizeof(uint32_t), &bytes)) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> b =
        [spec->device newBufferWithLength:bytes
                                  options:MTLResourceStorageModeShared];
    if (b == nil) {
        return BM_ERR_MEMORY;
    }
    spec->sc_prompt_tok = b;
    spec->prompt_tok_cap = prompt_len;
    return BM_OK;
}

static bm_status prepare_locked(bm_spec_decode_w4a16 *spec, uint32_t prompt_len,
                                uint32_t max_kv_len, bm_llm_mode prefill_mode,
                                char *message, size_t message_size)
{
    @autoreleasepool {
        // Prepare draft for seq_q = 2 (sync) and seq_q = 1 up to max_kv_len
        uint32_t d_sync_q = (max_kv_len >= 2u) ? 2u : 1u;
        bm_status st = bm_llm_w4a16_prepare(
            spec->draft, d_sync_q, max_kv_len - d_sync_q, BM_LLM_GPU, message,
            message_size);
        if (st == BM_OK && d_sync_q > 1u) {
            st = bm_llm_w4a16_prepare(spec->draft, 1u, max_kv_len - 1u,
                                      BM_LLM_GPU, message, message_size);
        }
        if (st != BM_OK) {
            return st;
        }

        // Prepare target for all verify batch widths 1 .. min(max_gamma + 1,
        // max_kv_len) so adaptive gamma changes never trigger compilation
        uint32_t max_v = spec->desc.max_gamma + 1u;
        if (max_v > max_kv_len) {
            max_v = max_kv_len;
        }
        for (uint32_t s = max_v; s >= 1u; s--) {
            st = bm_llm_w4a16_prepare(spec->target, s, max_kv_len - s,
                                      BM_LLM_GPU, message, message_size);
            if (st != BM_OK) {
                return st;
            }
        }

        if (prompt_len > 0u) {
            st = bm_llm_w4a16_prepare(spec->draft, prompt_len, 0u, prefill_mode,
                                      message, message_size);
            if (st == BM_OK) {
                st = bm_llm_w4a16_prepare(spec->target, prompt_len, 0u,
                                          prefill_mode, message, message_size);
            }
            if (st != BM_OK) {
                return st;
            }
        }
    }
    return BM_OK;
}

bm_status bm_spec_decode_w4a16_prepare(bm_spec_decode_w4a16 *spec,
                                       uint32_t prompt_len, uint32_t max_kv_len,
                                       char *message, size_t message_size)
{
    if (spec == NULL || max_kv_len == 0u || max_kv_len > spec->min_max_seq ||
        prompt_len > max_kv_len) {
        set_msg(message, message_size,
                "invalid prompt_len or max_kv_len for prepare");
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&spec->lock);
    bm_status st = prepare_locked(spec, prompt_len, max_kv_len, BM_LLM_AUTO,
                                  message, message_size);
    pthread_mutex_unlock(&spec->lock);
    return st;
}

static bm_status paged_prepare_locked(
    bm_spec_decode_w4a16 *spec,
    const bm_transformer_w4a16_paged_kv_desc *draft_paged,
    const bm_transformer_w4a16_paged_kv_desc *target_paged, char *message,
    size_t message_size)
{
    @autoreleasepool {
        bm_transformer_w4a16_paged_kv_desc dp = *draft_paged;
        dp.seq_q = 2u;
        bm_status st =
            bm_llm_w4a16_paged_prepare(spec->draft, &dp, message, message_size);
        if (st == BM_OK) {
            dp.seq_q = 1u;
            st = bm_llm_w4a16_paged_prepare(spec->draft, &dp, message,
                                            message_size);
        }
        if (st != BM_OK) {
            return st;
        }

        uint32_t max_v = spec->desc.max_gamma + 1u;
        if (max_v > BM_SPEC_PAGED_MAX_SEQ_Q) {
            max_v = BM_SPEC_PAGED_MAX_SEQ_Q;
        }
        bm_transformer_w4a16_paged_kv_desc tp = *target_paged;
        for (uint32_t s = max_v; s >= 1u; s--) {
            tp.seq_q = s;
            st = bm_llm_w4a16_paged_prepare(spec->target, &tp, message,
                                            message_size);
            if (st != BM_OK) {
                return st;
            }
        }
    }
    return BM_OK;
}

static bm_status validate_paged_descs(
    const bm_spec_decode_w4a16 *spec,
    const bm_transformer_w4a16_paged_kv_desc *draft_paged,
    const bm_transformer_w4a16_paged_kv_desc *target_paged)
{
    if (spec == NULL || draft_paged == NULL || target_paged == NULL) {
        return BM_ERR_ARG;
    }
    if (draft_paged->batch != 1u || target_paged->batch != 1u) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_transformer_w4a16_paged_kv_desc_check(
        &spec->desc.draft.layer, draft_paged, NULL);
    if (st != BM_OK) {
        return st;
    }
    return bm_transformer_w4a16_paged_kv_desc_check(&spec->desc.target.layer,
                                                    target_paged, NULL);
}

bm_status bm_spec_decode_w4a16_paged_prepare(
    bm_spec_decode_w4a16 *spec,
    const bm_transformer_w4a16_paged_kv_desc *draft_paged,
    const bm_transformer_w4a16_paged_kv_desc *target_paged, char *message,
    size_t message_size)
{
    bm_status st = validate_paged_descs(spec, draft_paged, target_paged);
    if (st != BM_OK) {
        set_msg(message, message_size,
                "invalid paged KV descriptors for speculative decoding");
        return st;
    }
    pthread_mutex_lock(&spec->lock);
    st = paged_prepare_locked(spec, draft_paged, target_paged, message,
                              message_size);
    pthread_mutex_unlock(&spec->lock);
    return st;
}

// ---------------------------------------------------------------------------
// Strict Float32 Verification & Lossless Rejection Sampling
// ---------------------------------------------------------------------------

typedef struct spec_cand {
    float val;
    uint32_t idx;
} spec_cand;

static inline int spec_cand_worse(spec_cand a, spec_cand b)
{
    return (a.val < b.val) || (a.val == b.val && a.idx > b.idx);
}

static void spec_heap_sift_down(spec_cand *heap, uint32_t n, uint32_t pos)
{
    spec_cand item = heap[pos];
    for (;;) {
        uint32_t left = (pos << 1) + 1u;
        if (left >= n) {
            break;
        }
        uint32_t worst = left;
        uint32_t right = left + 1u;
        if (right < n && spec_cand_worse(heap[right], heap[left])) {
            worst = right;
        }
        if (!spec_cand_worse(heap[worst], item)) {
            break;
        }
        heap[pos] = heap[worst];
        pos = worst;
    }
    heap[pos] = item;
}

static int spec_cmp_cand_desc(const void *pa, const void *pb)
{
    const spec_cand *a = pa;
    const spec_cand *b = pb;
    if (a->val > b->val) {
        return -1;
    }
    if (a->val < b->val) {
        return 1;
    }
    return (a->idx > b->idx) - (a->idx < b->idx);
}

static uint32_t cpu_argmax_nan_skip(const uint16_t *row, uint32_t vocab_size)
{
    float best_v = -INFINITY;
    uint32_t best_i = 0xFFFFFFFFu;
    for (uint32_t i = 0u; i < vocab_size; i++) {
        float v = f16_to_f32(row[i]);
        if (!isnan(v) && (best_i == 0xFFFFFFFFu || v > best_v)) {
            best_v = v;
            best_i = i;
        }
    }
    return best_i == 0xFFFFFFFFu ? 0u : best_i;
}

static bm_status build_filtered_probs_f32(const uint16_t *row,
                                          uint32_t vocab_size,
                                          const bm_llm_sample_params *sample,
                                          float *probs, spec_cand *cands_buf)
{
    memset(probs, 0, (size_t)vocab_size * sizeof(float));

    float max_v = -INFINITY;
    uint32_t max_i = 0u;
    for (uint32_t i = 0u; i < vocab_size; i++) {
        float v = f16_to_f32(row[i]);
        if (!isfinite(v)) {
            return BM_ERR_NONFINITE;
        }
        if (i == 0u || v > max_v) {
            max_v = v;
            max_i = i;
        }
    }

    const uint32_t k = (sample->top_k == 0u || sample->top_k > vocab_size)
                           ? vocab_size
                           : sample->top_k;
    if (k == 1u) {
        probs[max_i] = 1.0f;
        return BM_OK;
    }

    const float inv_t = 1.0f / sample->temperature;
    if (k == vocab_size && sample->top_p >= 1.0f) {
        double sum_p = 0.0;
        for (uint32_t i = 0u; i < vocab_size; i++) {
            float v = f16_to_f32(row[i]);
            float w = expf((v - max_v) * inv_t);
            probs[i] = w;
            sum_p += (double)w;
        }
        double inv_sum = 1.0 / sum_p;
        for (uint32_t i = 0u; i < vocab_size; i++) {
            probs[i] = (float)((double)probs[i] * inv_sum);
        }
        return BM_OK;
    }

    if (k < vocab_size) {
        for (uint32_t i = 0u; i < k; i++) {
            cands_buf[i] = (spec_cand){f16_to_f32(row[i]), i};
        }
        for (uint32_t p = k >> 1; p > 0u; p--) {
            spec_heap_sift_down(cands_buf, k, p - 1u);
        }
        for (uint32_t i = k; i < vocab_size; i++) {
            spec_cand cur = {f16_to_f32(row[i]), i};
            if (spec_cand_worse(cands_buf[0], cur)) {
                cands_buf[0] = cur;
                spec_heap_sift_down(cands_buf, k, 0u);
            }
        }
    } else {
        for (uint32_t i = 0u; i < vocab_size; i++) {
            cands_buf[i] = (spec_cand){f16_to_f32(row[i]), i};
        }
    }
    qsort(cands_buf, k, sizeof *cands_buf, spec_cmp_cand_desc);

    const float top_v = cands_buf[0].val;
    double total_sum = 0.0;
    for (uint32_t i = 0u; i < k; i++) {
        float w = expf((cands_buf[i].val - top_v) * inv_t);
        cands_buf[i].val = w;
        total_sum += (double)w;
    }

    const double p_thresh = (double)sample->top_p * total_sum;
    double kept_sum = 0.0;
    uint32_t cut = 0u;
    for (uint32_t i = 0u; i < k; i++) {
        kept_sum += (double)cands_buf[i].val;
        cut = i + 1u;
        if (kept_sum >= p_thresh) {
            break;
        }
    }

    const double inv_kept = 1.0 / kept_sum;
    for (uint32_t i = 0u; i < cut; i++) {
        probs[cands_buf[i].idx] = (float)((double)cands_buf[i].val * inv_kept);
    }
    return BM_OK;
}

static uint32_t sample_from_probs(const float *probs, uint32_t vocab_size,
                                  double total_mass, double u)
{
    double target = u * total_mass;
    double acc = 0.0;
    uint32_t last_pos = 0u;
    for (uint32_t i = 0u; i < vocab_size; i++) {
        float p = probs[i];
        if (p > 0.0f) {
            last_pos = i;
            acc += (double)p;
            if (acc > target) {
                return i;
            }
        }
    }
    return last_pos;
}

bm_status bm_spec_verify_f16(const uint32_t *draft_tokens,
                             const uint16_t *draft_logits_f16,
                             const uint16_t *target_logits_f16,
                             uint32_t vocab_size, uint32_t gamma,
                             const bm_llm_sample_params *sample,
                             uint64_t *rng_state, uint32_t *out_tokens,
                             uint32_t *n_accepted_out, uint32_t *n_emitted_out)
{
    if (draft_tokens == NULL || target_logits_f16 == NULL ||
        vocab_size == 0u || gamma == 0u || gamma > BM_SPEC_MAX_GAMMA ||
        out_tokens == NULL || n_accepted_out == NULL || n_emitted_out == NULL ||
        !valid_sample_params(sample)) {
        return BM_ERR_ARG;
    }
    for (uint32_t i = 0u; i < gamma; i++) {
        if (draft_tokens[i] >= vocab_size) {
            return BM_ERR_RANGE;
        }
    }

    const int greedy = (sample == NULL || sample->temperature == 0.0f);
    if (greedy) {
        uint32_t k = 0u;
        for (; k < gamma; k++) {
            uint32_t t = cpu_argmax_nan_skip(
                target_logits_f16 + (size_t)k * vocab_size, vocab_size);
            if (t == draft_tokens[k]) {
                out_tokens[k] = draft_tokens[k];
            } else {
                out_tokens[k] = t;
                *n_accepted_out = k;
                *n_emitted_out = k + 1u;
                return BM_OK;
            }
        }
        out_tokens[gamma] = cpu_argmax_nan_skip(
            target_logits_f16 + (size_t)gamma * vocab_size, vocab_size);
        *n_accepted_out = gamma;
        *n_emitted_out = gamma + 1u;
        return BM_OK;
    }

    if (draft_logits_f16 == NULL || rng_state == NULL) {
        return BM_ERR_ARG;
    }

    // Atomic finiteness check across all draft and target rows before touching
    // rng_state or out_tokens
    const size_t n_draft_elems = (size_t)gamma * (size_t)vocab_size;
    const size_t n_target_elems = (size_t)(gamma + 1u) * (size_t)vocab_size;
    for (size_t i = 0u; i < n_draft_elems; i++) {
        if (!f16_is_finite(draft_logits_f16[i])) {
            return BM_ERR_NONFINITE;
        }
    }
    for (size_t i = 0u; i < n_target_elems; i++) {
        if (!f16_is_finite(target_logits_f16[i])) {
            return BM_ERR_NONFINITE;
        }
    }

    const uint32_t k_eff = (sample->top_k == 0u || sample->top_k > vocab_size)
                               ? vocab_size
                               : sample->top_k;
    const int need_cands = !(k_eff == 1u ||
                             (k_eff == vocab_size && sample->top_p >= 1.0f));

    float *q_prob = malloc((size_t)vocab_size * sizeof(float));
    float *p_prob = malloc((size_t)vocab_size * sizeof(float));
    spec_cand *cands =
        need_cands ? malloc((size_t)k_eff * sizeof(spec_cand)) : NULL;
    if (q_prob == NULL || p_prob == NULL || (need_cands && cands == NULL)) {
        free(q_prob);
        free(p_prob);
        free(cands);
        return BM_ERR_MEMORY;
    }

    bm_status st = BM_OK;
    uint32_t k = 0u;
    for (; k < gamma; k++) {
        st = build_filtered_probs_f32(draft_logits_f16 + (size_t)k * vocab_size,
                                      vocab_size, sample, q_prob, cands);
        if (st != BM_OK) {
            break;
        }
        st = build_filtered_probs_f32(
            target_logits_f16 + (size_t)k * vocab_size, vocab_size, sample,
            p_prob, cands);
        if (st != BM_OK) {
            break;
        }

        const uint32_t x = draft_tokens[k];
        const float qx = q_prob[x];
        const float px = p_prob[x];
        const double u = rng_uniform01(rng_state);
        if (qx > 0.0f && u * (double)qx <= (double)px) {
            out_tokens[k] = x;
            continue;
        }

        // First rejection at k: sample replacement from normalized residual
        // max(0, p_k - q_k), falling back to p_k if residual mass is zero
        double z_sum = 0.0;
        double p_sum = 0.0;
        for (uint32_t v = 0u; v < vocab_size; v++) {
            float diff = p_prob[v] - q_prob[v];
            float r = diff > 0.0f ? diff : 0.0f;
            q_prob[v] = r;
            z_sum += (double)r;
            p_sum += (double)p_prob[v];
        }
        const double u2 = rng_uniform01(rng_state);
        uint32_t repl = (z_sum > 0.0)
                            ? sample_from_probs(q_prob, vocab_size, z_sum, u2)
                            : sample_from_probs(p_prob, vocab_size, p_sum, u2);
        out_tokens[k] = repl;
        *n_accepted_out = k;
        *n_emitted_out = k + 1u;
        free(q_prob);
        free(p_prob);
        free(cands);
        return BM_OK;
    }

    if (st == BM_OK) {
        // All gamma draft tokens accepted: sample bonus token from p_gamma
        st = build_filtered_probs_f32(
            target_logits_f16 + (size_t)gamma * vocab_size, vocab_size, sample,
            p_prob, cands);
        if (st == BM_OK) {
            double p_sum = 0.0;
            for (uint32_t v = 0u; v < vocab_size; v++) {
                p_sum += (double)p_prob[v];
            }
            const double ub = rng_uniform01(rng_state);
            out_tokens[gamma] = sample_from_probs(p_prob, vocab_size, p_sum, ub);
            *n_accepted_out = gamma;
            *n_emitted_out = gamma + 1u;
        }
    }

    free(q_prob);
    free(p_prob);
    free(cands);
    return st;
}

// ---------------------------------------------------------------------------
// Metal Encoding Helpers & Command Buffer Wait
// ---------------------------------------------------------------------------

static bm_status wait_cb(bm_spec_decode_w4a16 *spec, id<MTLCommandBuffer> cb,
                         double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return BM_ERR_GPU;
        }
        CFTimeInterval s = cb.GPUStartTime;
        CFTimeInterval e = cb.GPUEndTime;
        *gpu_ns_out = (e > s && s > 0.0) ? (e - s) * 1e9 : 0.0;
        return BM_OK;
    }
    uint64_t sig = ++spec->signal_val;
    [cb encodeSignalEvent:spec->event value:sig];
    [cb commit];
    uint64_t spin_until = bm_cpu_now_ns() + BM_SPEC_SPIN_NS;
    BOOL ok = YES;
    while (spec->event.signaledValue < sig) {
        if (bm_cpu_now_ns() > spin_until) {
            ok = [spec->event waitUntilSignaledValue:sig
                                           timeoutMS:BM_SPEC_TIMEOUT_MS];
            break;
        }
        __asm__ volatile("yield");
    }
    if (!ok || cb.status == MTLCommandBufferStatusError) {
        return BM_ERR_GPU;
    }
    return BM_OK;
}

static bm_status encode_init_step(bm_spec_decode_w4a16 *spec,
                                  id<MTLCommandBuffer> cb,
                                  const bm_spec_decode_w4a16_step_state *state,
                                  uint32_t target_sl0)
{
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    spec_init_params p = {
        .cur_token = state->cur_token,
        .draft_sync_token = state->draft_sync_token,
        .draft_needs_sync = state->draft_needs_sync ? 1u : 0u,
        .pos = state->pos,
        .target_sl0 = target_sl0,
    };
    [enc setComputePipelineState:spec->p_init_step];
    [enc setBuffer:spec->sc_draft_tok offset:0 atIndex:0];
    [enc setBuffer:spec->sc_verify_tok offset:0 atIndex:1];
    [enc setBuffer:spec->sc_draft_sl offset:0 atIndex:2];
    [enc setBuffer:spec->sc_target_sl offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof p atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_draft_advance(bm_spec_decode_w4a16 *spec,
                                      id<MTLCommandBuffer> cb,
                                      uint32_t slot_idx, uint32_t next_draft_sl)
{
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    spec_adv_params p = {
        .slot_idx = slot_idx,
        .next_draft_sl = next_draft_sl,
    };
    [enc setComputePipelineState:spec->p_draft_advance];
    [enc setBuffer:spec->sc_draft_argmax offset:0 atIndex:0];
    [enc setBuffer:spec->sc_draft_tok offset:0 atIndex:1];
    [enc setBuffer:spec->sc_verify_tok offset:0 atIndex:2];
    [enc setBuffer:spec->sc_draft_sl offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof p atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_set_u32(bm_spec_decode_w4a16 *spec,
                                id<MTLCommandBuffer> cb, id<MTLBuffer> dst,
                                uint32_t val)
{
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:spec->p_set_u32];
    [enc setBuffer:dst offset:0 atIndex:0];
    [enc setBytes:&val length:sizeof val atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_argmax_and_verify(
    bm_spec_decode_w4a16 *spec, id<MTLCommandBuffer> cb,
    id<MTLBuffer> target_logits, uint32_t eff_gamma, uint32_t pos,
    int update_paged_sl, int update_draft_sl, id<MTLBuffer> caller_draft_sl,
    id<MTLBuffer> caller_target_sl)
{
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    const uint32_t v = spec->desc.target.vocab_size;
    const uint32_t n_rows = eff_gamma + 1u;
    uint32_t blocks = (v + 1023u) / 1024u;
    if (blocks == 0u) {
        blocks = 1u;
    }
    if (blocks > BM_SPEC_ARGMAX_MAX_BLOCKS) {
        blocks = BM_SPEC_ARGMAX_MAX_BLOCKS;
    }
    spec_argmax_params ap = {
        .vocab_size = v,
        .num_blocks = blocks,
        .num_rows = n_rows,
    };
    [enc setComputePipelineState:spec->p_argmax_s1];
    [enc setBuffer:target_logits offset:0 atIndex:0];
    [enc setBuffer:spec->sc_argmax_v offset:0 atIndex:1];
    [enc setBuffer:spec->sc_argmax_i offset:0 atIndex:2];
    [enc setBuffer:spec->sc_target_argmax offset:0 atIndex:3];
    [enc setBytes:&ap length:sizeof ap atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(blocks, n_rows, 1u)
        threadsPerThreadgroup:MTLSizeMake(BM_SPEC_ARGMAX_TG, 1u, 1u)];

    if (blocks > 1u) {
        [enc setComputePipelineState:spec->p_argmax_s2];
        [enc setBuffer:spec->sc_argmax_v offset:0 atIndex:0];
        [enc setBuffer:spec->sc_argmax_i offset:0 atIndex:1];
        [enc setBuffer:spec->sc_target_argmax offset:0 atIndex:2];
        [enc setBytes:&ap length:sizeof ap atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, n_rows, 1u)
            threadsPerThreadgroup:MTLSizeMake(BM_SPEC_ARGMAX_TG, 1u, 1u)];
    }

    spec_verify_params vp = {
        .eff_gamma = eff_gamma,
        .pos = pos,
        .update_paged_sl = update_paged_sl ? 1u : 0u,
        .update_draft_sl = update_draft_sl ? 1u : 0u,
    };
    [enc setComputePipelineState:spec->p_greedy_verify];
    [enc setBuffer:spec->sc_verify_tok offset:0 atIndex:0];
    [enc setBuffer:spec->sc_target_argmax offset:0 atIndex:1];
    [enc setBuffer:spec->sc_result offset:0 atIndex:2];
    [enc setBuffer:caller_draft_sl != nil ? caller_draft_sl : spec->sc_dummy_u32
            offset:0
           atIndex:3];
    [enc setBuffer:caller_target_sl != nil ? caller_target_sl
                                           : spec->sc_dummy_u32
            offset:0
           atIndex:4];
    [enc setBytes:&vp length:sizeof vp atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_paged_target_verify(
    bm_spec_decode_w4a16 *spec, id<MTLCommandBuffer> cb,
    const bm_llm_w4a16_weights *target_weights,
    const bm_llm_w4a16_paged_kv_cache *target_kv_run,
    const bm_transformer_w4a16_paged_kv_desc *target_paged, uint32_t eff_gamma,
    uint32_t pos, id<MTLBuffer> dst_logits)
{
    const uint32_t n_verify = eff_gamma + 1u;
    bm_transformer_w4a16_paged_kv_desc tpd = *target_paged;
    if (n_verify <= BM_SPEC_PAGED_MAX_SEQ_Q) {
        tpd.seq_q = n_verify;
        return bm_llm_w4a16_paged_forward_encode(
            spec->target, (__bridge void *)cb, target_weights, target_kv_run,
            (__bridge void *)spec->sc_verify_tok, &tpd, 0,
            (__bridge void *)dst_logits, NULL);
    }

    // eff_gamma == 16 (n_verify == 17): split causally as 16 + 1 inside the
    // same single command buffer with bit-exact paged attention
    tpd.seq_q = 16u;
    bm_status st = bm_llm_w4a16_paged_forward_encode(
        spec->target, (__bridge void *)cb, target_weights, target_kv_run,
        (__bridge void *)spec->sc_verify_tok, &tpd, 0,
        (__bridge void *)dst_logits, NULL);
    if (st != BM_OK) {
        return st;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    uint32_t sl17 = pos + 17u;
    [enc setComputePipelineState:spec->p_split17_prep];
    [enc setBuffer:spec->sc_verify_tok offset:0 atIndex:0];
    [enc setBuffer:spec->sc_draft_tok offset:0 atIndex:1];
    [enc setBuffer:spec->sc_target_sl offset:0 atIndex:2];
    [enc setBytes:&sl17 length:sizeof sl17 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    [enc endEncoding];

    tpd.seq_q = 1u;
    st = bm_llm_w4a16_paged_forward_encode(
        spec->target, (__bridge void *)cb, target_weights, target_kv_run,
        (__bridge void *)spec->sc_draft_tok, &tpd, 1,
        (__bridge void *)spec->sc_logits_row16, NULL);
    if (st != BM_OK) {
        return st;
    }

    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (blit == nil) {
        return BM_ERR_METAL;
    }
    const size_t row_bytes = (size_t)spec->desc.target.vocab_size * 2u;
    [blit copyFromBuffer:spec->sc_logits_row16
             sourceOffset:0u
                 toBuffer:dst_logits
        destinationOffset:16u * row_bytes
                     size:row_bytes];
    [blit endEncoding];
    return BM_OK;
}

static bm_status validate_step_state(const bm_spec_decode_w4a16 *spec,
                                     const bm_spec_decode_w4a16_step_state *s,
                                     uint32_t limit_seq)
{
    if (s == NULL) {
        return BM_ERR_ARG;
    }
    if (s->cur_gamma == 0u || s->cur_gamma > spec->desc.max_gamma) {
        return BM_ERR_ARG;
    }
    if (s->draft_needs_sync != 0 && s->draft_needs_sync != 1) {
        return BM_ERR_ARG;
    }
    if (s->draft_needs_sync && s->pos == 0u) {
        return BM_ERR_ARG;
    }
    if (s->pos >= limit_seq) {
        return BM_ERR_ARG;
    }
    const uint32_t v = spec->desc.target.vocab_size;
    if (s->cur_token >= v || (s->draft_needs_sync && s->draft_sync_token >= v)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

static uint32_t compute_eff_gamma(uint32_t cur_gamma, uint32_t max_emit_cap,
                                  uint32_t limit_seq, uint32_t pos)
{
    if (pos + 1u >= limit_seq || max_emit_cap <= 1u) {
        return 0u;
    }
    uint32_t g = cur_gamma;
    uint32_t cap_seq = limit_seq - pos - 1u;
    if (g > cap_seq) {
        g = cap_seq;
    }
    if (max_emit_cap != UINT32_MAX && g > max_emit_cap - 1u) {
        g = max_emit_cap - 1u;
    }
    return g;
}

static void apply_adaptive_gamma(const bm_spec_decode_w4a16_desc *d,
                                 bm_spec_decode_w4a16_step_state *state,
                                 uint32_t eff_gamma, uint32_t n_accepted)
{
    if (!d->adaptive_gamma || eff_gamma == 0u || eff_gamma != state->cur_gamma) {
        return;
    }
    if (n_accepted == eff_gamma && state->cur_gamma < d->max_gamma) {
        state->cur_gamma += 1u;
    } else if (n_accepted == 0u && state->cur_gamma > 1u) {
        state->cur_gamma -= 1u;
    }
}

static void commit_step_outputs(const bm_spec_decode_w4a16_desc *d,
                                bm_spec_decode_w4a16_step_state *state,
                                uint32_t eff_gamma, const uint32_t *emitted,
                                uint32_t n_acc, uint32_t n_emit,
                                int draft_needs_sync, uint32_t draft_sync_tok,
                                uint32_t *out_tokens, uint32_t *n_accepted_out,
                                uint32_t *n_emitted_out)
{
    if (out_tokens != NULL) {
        memcpy(out_tokens, emitted, (size_t)n_emit * sizeof(uint32_t));
    }
    if (n_accepted_out != NULL) {
        *n_accepted_out = n_acc;
    }
    if (n_emitted_out != NULL) {
        *n_emitted_out = n_emit;
    }
    state->pos += n_emit;
    state->cur_token = emitted[n_emit - 1u];
    state->draft_needs_sync = draft_needs_sync;
    state->draft_sync_token = draft_needs_sync ? draft_sync_tok : 0u;
    apply_adaptive_gamma(d, state, eff_gamma, n_acc);
}

static bm_status write_paged_sl_pair(bm_spec_decode_w4a16 *spec,
                                     id<MTLBuffer> draft_sl,
                                     id<MTLBuffer> target_sl,
                                     int update_draft, uint32_t d_val,
                                     uint32_t t_val)
{
    int t_priv = (target_sl.storageMode == MTLStorageModePrivate ||
                  target_sl.contents == NULL);
    int d_priv = update_draft &&
                 (draft_sl.storageMode == MTLStorageModePrivate ||
                  draft_sl.contents == NULL);
    if (!t_priv && !d_priv) {
        *(uint32_t *)target_sl.contents = t_val;
        if (update_draft) {
            *(uint32_t *)draft_sl.contents = d_val;
        }
        return BM_OK;
    }
    id<MTLCommandBuffer> cb = [spec->queue commandBuffer];
    if (cb == nil) {
        return BM_ERR_METAL;
    }
    bm_status st = encode_set_u32(spec, cb, target_sl, t_val);
    if (st == BM_OK && update_draft) {
        st = encode_set_u32(spec, cb, draft_sl, d_val);
    }
    if (st != BM_OK) {
        return st;
    }
    return wait_cb(spec, cb, NULL);
}

// ---------------------------------------------------------------------------
// Core Strided FP16 Step (1-CB Greedy, Multi-CB Greedy, and Stochastic)
// ---------------------------------------------------------------------------

static bm_status step_strided_locked(
    bm_spec_decode_w4a16 *spec, const bm_llm_w4a16_weights *draft_weights,
    const bm_llm_w4a16_kv_cache *draft_kv,
    const bm_llm_w4a16_weights *target_weights,
    const bm_llm_w4a16_kv_cache *target_kv,
    bm_spec_decode_w4a16_step_state *state, uint32_t max_emit_cap,
    const bm_llm_sample_params *sample, uint64_t *rng_state,
    void *target_logits_buf, uint32_t *out_tokens, uint32_t *n_accepted_out,
    uint32_t *n_emitted_out, double *gpu_ns_out)
{
    const uint32_t v = spec->desc.target.vocab_size;
    const uint32_t pos = state->pos;
    const uint32_t eff_gamma =
        compute_eff_gamma(state->cur_gamma, max_emit_cap, spec->min_max_seq,
                          pos);
    const uint32_t n_verify = eff_gamma + 1u;

    if (target_logits_buf != NULL &&
        !buf_ok(target_logits_buf, (size_t)n_verify * (size_t)v * 2u)) {
        return BM_ERR_ARG;
    }

    const int greedy = (sample == NULL || sample->temperature == 0.0f);
    const int use_1cb =
        greedy && atomic_load_explicit(&spec->gpu_chain, memory_order_acquire);

    @autoreleasepool {
        id<MTLBuffer> dst_logits =
            (target_logits_buf != NULL)
                ? (__bridge id<MTLBuffer>)target_logits_buf
                : spec->sc_target_logits_priv;

        if (use_1cb) {
            id<MTLCommandBuffer> cb = [spec->queue commandBuffer];
            if (cb == nil) {
                return BM_ERR_METAL;
            }
            bm_status st = encode_init_step(spec, cb, state, pos + n_verify);
            if (st != BM_OK) {
                return st;
            }
            for (uint32_t g = 0u; g < eff_gamma; g++) {
                uint32_t d_seq_q = (g == 0u && state->draft_needs_sync) ? 2u : 1u;
                uint32_t d_pos =
                    (g == 0u && state->draft_needs_sync) ? (pos - 1u) : (pos + g);
                st = bm_llm_w4a16_forward_encode(
                    spec->draft, (__bridge void *)cb, draft_weights, draft_kv,
                    (__bridge void *)spec->sc_draft_tok, d_seq_q, d_pos, 1,
                    NULL, (__bridge void *)spec->sc_draft_argmax);
                if (st != BM_OK) {
                    return st;
                }
                st = encode_draft_advance(spec, cb, g + 1u, pos + g + 2u);
                if (st != BM_OK) {
                    return st;
                }
            }
            st = bm_llm_w4a16_forward_encode(
                spec->target, (__bridge void *)cb, target_weights, target_kv,
                (__bridge void *)spec->sc_verify_tok, n_verify, pos,
                (n_verify == 1u) ? 1 : 0, (__bridge void *)dst_logits, NULL);
            if (st != BM_OK) {
                return st;
            }
            st = encode_argmax_and_verify(spec, cb, dst_logits, eff_gamma, pos,
                                          0, 0, nil, nil);
            if (st != BM_OK) {
                return st;
            }
            st = wait_cb(spec, cb, gpu_ns_out);
            if (st != BM_OK) {
                return st;
            }
            const spec_gpu_result *res =
                (const spec_gpu_result *)spec->sc_result.contents;
            commit_step_outputs(&spec->desc, state, eff_gamma,
                                res->emitted_tokens, res->n_accepted,
                                res->n_emitted, res->draft_needs_sync != 0u,
                                res->draft_sync_tok, out_tokens, n_accepted_out,
                                n_emitted_out);
            return BM_OK;
        }

        // Multi-CB host-chained greedy OR lossless stochastic rejection sampling
        double total_gpu_ns = 0.0;
        uint32_t draft_toks[BM_SPEC_MAX_GAMMA];
        uint32_t verify_toks[BM_SPEC_MAX_GAMMA + 1u];
        verify_toks[0] = state->cur_token;

        if (!greedy) {
            bm_status est = ensure_stochastic_scratch(spec);
            if (est != BM_OK) {
                return est;
            }
        }

        for (uint32_t g = 0u; g < eff_gamma; g++) {
            uint32_t in_toks[2];
            uint32_t d_seq_q = 1u;
            uint32_t d_pos = pos + g;
            if (g == 0u && state->draft_needs_sync) {
                in_toks[0] = state->draft_sync_token;
                in_toks[1] = state->cur_token;
                d_seq_q = 2u;
                d_pos = pos - 1u;
            } else {
                in_toks[0] = (g == 0u) ? state->cur_token : draft_toks[g - 1u];
            }
            double dgns = 0.0;
            bm_status st = BM_OK;
            if (greedy) {
                st = bm_llm_w4a16_forward(
                    spec->draft, draft_weights, draft_kv, in_toks, d_seq_q,
                    d_pos, 1, NULL, &draft_toks[g], BM_LLM_GPU,
                    gpu_ns_out != NULL ? &dgns : NULL);
            } else {
                st = bm_llm_w4a16_forward(
                    spec->draft, draft_weights, draft_kv, in_toks, d_seq_q,
                    d_pos, 1, (__bridge void *)spec->sc_draft_row_shared, NULL,
                    BM_LLM_GPU, gpu_ns_out != NULL ? &dgns : NULL);
                if (st == BM_OK) {
                    uint16_t *dst_row =
                        (uint16_t *)spec->sc_draft_logits_shared.contents +
                        (size_t)g * v;
                    memcpy(dst_row, spec->sc_draft_row_shared.contents,
                           (size_t)v * 2u);
                    st = bm_llm_sample_f16(dst_row, v, sample, rng_state,
                                           &draft_toks[g]);
                }
            }
            if (st != BM_OK) {
                return st;
            }
            total_gpu_ns += dgns;
            verify_toks[g + 1u] = draft_toks[g];
        }

        if (greedy) {
            // Target verification + GPU argmax + verify in its own final CB
            id<MTLBuffer> tmp_vtok = [spec->device
                newBufferWithBytes:verify_toks
                            length:(size_t)n_verify * sizeof(uint32_t)
                           options:MTLResourceStorageModeShared];
            if (tmp_vtok == nil) {
                return BM_ERR_MEMORY;
            }
            id<MTLCommandBuffer> cb = [spec->queue commandBuffer];
            if (cb == nil) {
                return BM_ERR_METAL;
            }
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            if (blit == nil) {
                return BM_ERR_METAL;
            }
            [blit copyFromBuffer:tmp_vtok
                     sourceOffset:0u
                         toBuffer:spec->sc_verify_tok
                destinationOffset:0u
                             size:(size_t)n_verify * sizeof(uint32_t)];
            [blit endEncoding];

            bm_status st = bm_llm_w4a16_forward_encode(
                spec->target, (__bridge void *)cb, target_weights, target_kv,
                (__bridge void *)spec->sc_verify_tok, n_verify, pos,
                (n_verify == 1u) ? 1 : 0, (__bridge void *)dst_logits, NULL);
            if (st != BM_OK) {
                return st;
            }
            st = encode_argmax_and_verify(spec, cb, dst_logits, eff_gamma, pos,
                                          0, 0, nil, nil);
            if (st != BM_OK) {
                return st;
            }
            double tgns = 0.0;
            st = wait_cb(spec, cb, gpu_ns_out != NULL ? &tgns : NULL);
            if (st != BM_OK) {
                return st;
            }
            total_gpu_ns += tgns;
            if (gpu_ns_out != NULL) {
                *gpu_ns_out = total_gpu_ns;
            }
            const spec_gpu_result *res =
                (const spec_gpu_result *)spec->sc_result.contents;
            commit_step_outputs(&spec->desc, state, eff_gamma,
                                res->emitted_tokens, res->n_accepted,
                                res->n_emitted, res->draft_needs_sync != 0u,
                                res->draft_sync_tok, out_tokens, n_accepted_out,
                                n_emitted_out);
            return BM_OK;
        }

        // Stochastic target verification
        id<MTLBuffer> t_out = (target_logits_buf != NULL)
                                  ? (__bridge id<MTLBuffer>)target_logits_buf
                                  : spec->sc_target_logits_shared;
        int t_priv = (t_out.storageMode == MTLStorageModePrivate ||
                      t_out.contents == NULL);
        double tgns = 0.0;
        bm_status st = bm_llm_w4a16_forward(
            spec->target, target_weights, target_kv, verify_toks, n_verify, pos,
            (n_verify == 1u) ? 1 : 0, (__bridge void *)t_out, NULL, BM_LLM_GPU,
            gpu_ns_out != NULL ? &tgns : NULL);
        if (st != BM_OK) {
            return st;
        }
        total_gpu_ns += tgns;

        const uint16_t *t_host = NULL;
        if (t_priv) {
            id<MTLCommandBuffer> cb = [spec->queue commandBuffer];
            id<MTLBlitCommandEncoder> blit =
                cb != nil ? [cb blitCommandEncoder] : nil;
            if (blit == nil) {
                return BM_ERR_METAL;
            }
            [blit copyFromBuffer:t_out
                     sourceOffset:0u
                         toBuffer:spec->sc_target_logits_shared
                destinationOffset:0u
                             size:(size_t)n_verify * (size_t)v * 2u];
            [blit endEncoding];
            st = wait_cb(spec, cb, NULL);
            if (st != BM_OK) {
                return st;
            }
            t_host = (const uint16_t *)spec->sc_target_logits_shared.contents;
        } else {
            t_host = (const uint16_t *)t_out.contents;
        }

        uint32_t emitted[BM_SPEC_MAX_GAMMA + 1u];
        uint32_t n_acc = 0u, n_emit = 0u;
        if (eff_gamma == 0u) {
            st = bm_llm_sample_f16(t_host, v, sample, rng_state, &emitted[0]);
            if (st != BM_OK) {
                return st;
            }
            n_acc = 0u;
            n_emit = 1u;
        } else {
            st = bm_spec_verify_f16(
                draft_toks,
                (const uint16_t *)spec->sc_draft_logits_shared.contents, t_host,
                v, eff_gamma, sample, rng_state, emitted, &n_acc, &n_emit);
            if (st != BM_OK) {
                return st;
            }
        }

        if (gpu_ns_out != NULL) {
            *gpu_ns_out = total_gpu_ns;
        }
        int needs_sync = (eff_gamma > 0u && n_acc == eff_gamma) ? 1 : 0;
        uint32_t sync_tok = needs_sync ? draft_toks[eff_gamma - 1u] : 0u;
        commit_step_outputs(&spec->desc, state, eff_gamma, emitted, n_acc,
                            n_emit, needs_sync, sync_tok, out_tokens,
                            n_accepted_out, n_emitted_out);
    }
    return BM_OK;
}

bm_status bm_spec_decode_w4a16_step(
    bm_spec_decode_w4a16 *spec, const bm_llm_w4a16_weights *draft_weights,
    const bm_llm_w4a16_kv_cache *draft_kv,
    const bm_llm_w4a16_weights *target_weights,
    const bm_llm_w4a16_kv_cache *target_kv,
    bm_spec_decode_w4a16_step_state *state,
    const bm_llm_sample_params *sample, uint64_t *rng_state,
    void *target_logits_buf, uint32_t *out_tokens, uint32_t *n_accepted_out,
    uint32_t *n_emitted_out, double *gpu_ns_out)
{
    if (spec == NULL || draft_weights == NULL || draft_kv == NULL ||
        draft_weights->layers == NULL || draft_kv->k == NULL ||
        draft_kv->v == NULL || target_weights == NULL || target_kv == NULL ||
        target_weights->layers == NULL || target_kv->k == NULL ||
        target_kv->v == NULL || !valid_sample_params(sample)) {
        return BM_ERR_ARG;
    }
    if (sample != NULL && sample->temperature > 0.0f && rng_state == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = validate_step_state(spec, state, spec->min_max_seq);
    if (st != BM_OK) {
        return st;
    }

    pthread_mutex_lock(&spec->lock);
    st = step_strided_locked(spec, draft_weights, draft_kv, target_weights,
                             target_kv, state, UINT32_MAX, sample, rng_state,
                             target_logits_buf, out_tokens, n_accepted_out,
                             n_emitted_out, gpu_ns_out);
    pthread_mutex_unlock(&spec->lock);
    return st;
}

// ---------------------------------------------------------------------------
// Core Paged (NATIVE / I8 / Q4) Step with Zero-Copy seq_lens Rollback
// ---------------------------------------------------------------------------

static bm_status step_paged_locked(
    bm_spec_decode_w4a16 *spec, const bm_llm_w4a16_weights *draft_weights,
    const bm_llm_w4a16_paged_kv_cache *draft_kv,
    const bm_transformer_w4a16_paged_kv_desc *draft_paged,
    const bm_llm_w4a16_weights *target_weights,
    const bm_llm_w4a16_paged_kv_cache *target_kv,
    const bm_transformer_w4a16_paged_kv_desc *target_paged,
    bm_spec_decode_w4a16_step_state *state, uint32_t max_emit_cap,
    const bm_llm_sample_params *sample, uint64_t *rng_state,
    void *target_logits_buf, uint32_t *out_tokens, uint32_t *n_accepted_out,
    uint32_t *n_emitted_out, double *gpu_ns_out)
{
    const uint32_t v = spec->desc.target.vocab_size;
    const uint32_t min_kv =
        (draft_paged->max_seq_kv < target_paged->max_seq_kv)
            ? draft_paged->max_seq_kv
            : target_paged->max_seq_kv;
    const uint32_t pos = state->pos;
    const uint32_t eff_gamma =
        compute_eff_gamma(state->cur_gamma, max_emit_cap, min_kv, pos);
    const uint32_t n_verify = eff_gamma + 1u;

    if (target_logits_buf != NULL &&
        !buf_ok(target_logits_buf, (size_t)n_verify * (size_t)v * 2u)) {
        return BM_ERR_ARG;
    }

    const int greedy = (sample == NULL || sample->temperature == 0.0f);
    const int use_1cb =
        greedy && atomic_load_explicit(&spec->gpu_chain, memory_order_acquire);

    bm_llm_w4a16_paged_kv_cache d_kv_run = *draft_kv;
    d_kv_run.seq_lens = (__bridge void *)spec->sc_draft_sl;
    d_kv_run.pos_offsets = NULL;

    bm_llm_w4a16_paged_kv_cache t_kv_run = *target_kv;
    t_kv_run.seq_lens = (__bridge void *)spec->sc_target_sl;
    t_kv_run.pos_offsets = NULL;

    const uint32_t target_sl0 =
        (n_verify <= BM_SPEC_PAGED_MAX_SEQ_Q) ? (pos + n_verify) : (pos + 16u);

    @autoreleasepool {
        id<MTLBuffer> dst_logits =
            (target_logits_buf != NULL)
                ? (__bridge id<MTLBuffer>)target_logits_buf
                : spec->sc_target_logits_priv;
        id<MTLBuffer> caller_d_sl = (__bridge id<MTLBuffer>)draft_kv->seq_lens;
        id<MTLBuffer> caller_t_sl = (__bridge id<MTLBuffer>)target_kv->seq_lens;

        if (use_1cb) {
            id<MTLCommandBuffer> cb = [spec->queue commandBuffer];
            if (cb == nil) {
                return BM_ERR_METAL;
            }
            bm_status st = encode_init_step(spec, cb, state, target_sl0);
            if (st != BM_OK) {
                return st;
            }
            bm_transformer_w4a16_paged_kv_desc dpd = *draft_paged;
            for (uint32_t g = 0u; g < eff_gamma; g++) {
                dpd.seq_q = (g == 0u && state->draft_needs_sync) ? 2u : 1u;
                st = bm_llm_w4a16_paged_forward_encode(
                    spec->draft, (__bridge void *)cb, draft_weights, &d_kv_run,
                    (__bridge void *)spec->sc_draft_tok, &dpd, 1, NULL,
                    (__bridge void *)spec->sc_draft_argmax);
                if (st != BM_OK) {
                    return st;
                }
                st = encode_draft_advance(spec, cb, g + 1u, pos + g + 2u);
                if (st != BM_OK) {
                    return st;
                }
            }
            st = encode_paged_target_verify(spec, cb, target_weights, &t_kv_run,
                                            target_paged, eff_gamma, pos,
                                            dst_logits);
            if (st != BM_OK) {
                return st;
            }
            st = encode_argmax_and_verify(spec, cb, dst_logits, eff_gamma, pos,
                                          1, eff_gamma > 0u ? 1 : 0,
                                          caller_d_sl, caller_t_sl);
            if (st != BM_OK) {
                return st;
            }
            st = wait_cb(spec, cb, gpu_ns_out);
            if (st != BM_OK) {
                return st;
            }
            const spec_gpu_result *res =
                (const spec_gpu_result *)spec->sc_result.contents;
            commit_step_outputs(&spec->desc, state, eff_gamma,
                                res->emitted_tokens, res->n_accepted,
                                res->n_emitted, res->draft_needs_sync != 0u,
                                res->draft_sync_tok, out_tokens, n_accepted_out,
                                n_emitted_out);
            return BM_OK;
        }

        // Multi-CB host-chained greedy OR lossless stochastic paged path
        double total_gpu_ns = 0.0;
        uint32_t draft_toks[BM_SPEC_MAX_GAMMA];
        uint32_t verify_toks[BM_SPEC_MAX_GAMMA + 1u];
        verify_toks[0] = state->cur_token;

        if (!greedy) {
            bm_status est = ensure_stochastic_scratch(spec);
            if (est != BM_OK) {
                return est;
            }
        }

        id<MTLBuffer> tmp_sl =
            [spec->device newBufferWithLength:16u
                                      options:MTLResourceStorageModeShared];
        if (tmp_sl == nil) {
            return BM_ERR_MEMORY;
        }
        bm_llm_w4a16_paged_kv_cache d_kv_host = *draft_kv;
        d_kv_host.seq_lens = (__bridge void *)tmp_sl;
        d_kv_host.pos_offsets = NULL;

        bm_transformer_w4a16_paged_kv_desc dpd = *draft_paged;
        for (uint32_t g = 0u; g < eff_gamma; g++) {
            uint32_t in_toks[2];
            if (g == 0u && state->draft_needs_sync) {
                in_toks[0] = state->draft_sync_token;
                in_toks[1] = state->cur_token;
                dpd.seq_q = 2u;
            } else {
                in_toks[0] = (g == 0u) ? state->cur_token : draft_toks[g - 1u];
                dpd.seq_q = 1u;
            }
            *(uint32_t *)tmp_sl.contents = pos + g + 1u;
            double dgns = 0.0;
            bm_status st = BM_OK;
            if (greedy) {
                st = bm_llm_w4a16_paged_forward(
                    spec->draft, draft_weights, &d_kv_host, in_toks, &dpd, 1,
                    NULL, &draft_toks[g], gpu_ns_out != NULL ? &dgns : NULL);
            } else {
                st = bm_llm_w4a16_paged_forward(
                    spec->draft, draft_weights, &d_kv_host, in_toks, &dpd, 1,
                    (__bridge void *)spec->sc_draft_row_shared, NULL,
                    gpu_ns_out != NULL ? &dgns : NULL);
                if (st == BM_OK) {
                    uint16_t *dst_row =
                        (uint16_t *)spec->sc_draft_logits_shared.contents +
                        (size_t)g * v;
                    memcpy(dst_row, spec->sc_draft_row_shared.contents,
                           (size_t)v * 2u);
                    st = bm_llm_sample_f16(dst_row, v, sample, rng_state,
                                           &draft_toks[g]);
                }
            }
            if (st != BM_OK) {
                return st;
            }
            total_gpu_ns += dgns;
            verify_toks[g + 1u] = draft_toks[g];
        }

        // Upload verify_toks and target_sl0 for target pass
        id<MTLBuffer> tmp_vtok = [spec->device
            newBufferWithBytes:verify_toks
                        length:(size_t)n_verify * sizeof(uint32_t)
                       options:MTLResourceStorageModeShared];
        if (tmp_vtok == nil) {
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [spec->queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (blit == nil) {
            return BM_ERR_METAL;
        }
        [blit copyFromBuffer:tmp_vtok
                 sourceOffset:0u
                     toBuffer:spec->sc_verify_tok
            destinationOffset:0u
                         size:(size_t)n_verify * sizeof(uint32_t)];
        [blit endEncoding];

        bm_status st =
            encode_set_u32(spec, cb, spec->sc_target_sl, target_sl0);
        if (st != BM_OK) {
            return st;
        }

        id<MTLBuffer> t_out =
            greedy ? dst_logits
                   : ((target_logits_buf != NULL)
                          ? (__bridge id<MTLBuffer>)target_logits_buf
                          : spec->sc_target_logits_shared);
        st = encode_paged_target_verify(spec, cb, target_weights, &t_kv_run,
                                        target_paged, eff_gamma, pos, t_out);
        if (st != BM_OK) {
            return st;
        }

        if (greedy) {
            st = encode_argmax_and_verify(spec, cb, t_out, eff_gamma, pos, 1,
                                          eff_gamma > 0u ? 1 : 0, caller_d_sl,
                                          caller_t_sl);
            if (st != BM_OK) {
                return st;
            }
            double tgns = 0.0;
            st = wait_cb(spec, cb, gpu_ns_out != NULL ? &tgns : NULL);
            if (st != BM_OK) {
                return st;
            }
            total_gpu_ns += tgns;
            if (gpu_ns_out != NULL) {
                *gpu_ns_out = total_gpu_ns;
            }
            const spec_gpu_result *res =
                (const spec_gpu_result *)spec->sc_result.contents;
            commit_step_outputs(&spec->desc, state, eff_gamma,
                                res->emitted_tokens, res->n_accepted,
                                res->n_emitted, res->draft_needs_sync != 0u,
                                res->draft_sync_tok, out_tokens, n_accepted_out,
                                n_emitted_out);
            return BM_OK;
        }

        // Stochastic paged verification
        int t_priv = (t_out.storageMode == MTLStorageModePrivate ||
                      t_out.contents == NULL);
        if (t_priv) {
            id<MTLBlitCommandEncoder> b2 = [cb blitCommandEncoder];
            if (b2 == nil) {
                return BM_ERR_METAL;
            }
            [b2 copyFromBuffer:t_out
                     sourceOffset:0u
                         toBuffer:spec->sc_target_logits_shared
                destinationOffset:0u
                             size:(size_t)n_verify * (size_t)v * 2u];
            [b2 endEncoding];
        }
        double tgns = 0.0;
        st = wait_cb(spec, cb, gpu_ns_out != NULL ? &tgns : NULL);
        if (st != BM_OK) {
            return st;
        }
        total_gpu_ns += tgns;

        const uint16_t *t_host =
            t_priv ? (const uint16_t *)spec->sc_target_logits_shared.contents
                   : (const uint16_t *)t_out.contents;

        uint32_t emitted[BM_SPEC_MAX_GAMMA + 1u];
        uint32_t n_acc = 0u, n_emit = 0u;
        if (eff_gamma == 0u) {
            st = bm_llm_sample_f16(t_host, v, sample, rng_state, &emitted[0]);
            if (st != BM_OK) {
                return st;
            }
            n_acc = 0u;
            n_emit = 1u;
        } else {
            st = bm_spec_verify_f16(
                draft_toks,
                (const uint16_t *)spec->sc_draft_logits_shared.contents, t_host,
                v, eff_gamma, sample, rng_state, emitted, &n_acc, &n_emit);
            if (st != BM_OK) {
                return st;
            }
        }

        int needs_sync = (eff_gamma > 0u && n_acc == eff_gamma) ? 1 : 0;
        uint32_t sync_tok = needs_sync ? draft_toks[eff_gamma - 1u] : 0u;
        uint32_t next_pos = pos + n_emit;
        uint32_t d_sl_val = needs_sync ? (next_pos - 1u) : next_pos;
        st = write_paged_sl_pair(spec, caller_d_sl, caller_t_sl,
                                 eff_gamma > 0u ? 1 : 0, d_sl_val, next_pos);
        if (st != BM_OK) {
            return st;
        }
        if (gpu_ns_out != NULL) {
            *gpu_ns_out = total_gpu_ns;
        }
        commit_step_outputs(&spec->desc, state, eff_gamma, emitted, n_acc,
                            n_emit, needs_sync, sync_tok, out_tokens,
                            n_accepted_out, n_emitted_out);
    }
    return BM_OK;
}

bm_status bm_spec_decode_w4a16_paged_step(
    bm_spec_decode_w4a16 *spec, const bm_llm_w4a16_weights *draft_weights,
    const bm_llm_w4a16_paged_kv_cache *draft_kv,
    const bm_transformer_w4a16_paged_kv_desc *draft_paged,
    const bm_llm_w4a16_weights *target_weights,
    const bm_llm_w4a16_paged_kv_cache *target_kv,
    const bm_transformer_w4a16_paged_kv_desc *target_paged,
    bm_spec_decode_w4a16_step_state *state,
    const bm_llm_sample_params *sample, uint64_t *rng_state,
    void *target_logits_buf, uint32_t *out_tokens, uint32_t *n_accepted_out,
    uint32_t *n_emitted_out, double *gpu_ns_out)
{
    if (draft_weights == NULL || draft_kv == NULL ||
        draft_weights->layers == NULL || draft_kv->k_cache == NULL ||
        draft_kv->v_cache == NULL || target_weights == NULL ||
        target_kv == NULL || target_weights->layers == NULL ||
        target_kv->k_cache == NULL || target_kv->v_cache == NULL ||
        !valid_sample_params(sample)) {
        return BM_ERR_ARG;
    }
    if (draft_kv->pos_offsets != NULL || target_kv->pos_offsets != NULL) {
        return BM_ERR_ARG;
    }
    if (!buf_ok(draft_kv->seq_lens, sizeof(uint32_t)) ||
        !buf_ok(target_kv->seq_lens, sizeof(uint32_t))) {
        return BM_ERR_ARG;
    }
    if (sample != NULL && sample->temperature > 0.0f && rng_state == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = validate_paged_descs(spec, draft_paged, target_paged);
    if (st != BM_OK) {
        return st;
    }
    uint32_t min_kv = (draft_paged->max_seq_kv < target_paged->max_seq_kv)
                          ? draft_paged->max_seq_kv
                          : target_paged->max_seq_kv;
    st = validate_step_state(spec, state, min_kv);
    if (st != BM_OK) {
        return st;
    }

    pthread_mutex_lock(&spec->lock);
    st = step_paged_locked(spec, draft_weights, draft_kv, draft_paged,
                           target_weights, target_kv, target_paged, state,
                           UINT32_MAX, sample, rng_state, target_logits_buf,
                           out_tokens, n_accepted_out, n_emitted_out,
                           gpu_ns_out);
    pthread_mutex_unlock(&spec->lock);
    return st;
}

// ---------------------------------------------------------------------------
// Full End-to-End Prompt Prefill + Speculative Generation
// ---------------------------------------------------------------------------

static bm_status validate_prompt(const uint32_t *prompt_tokens,
                                 uint32_t prompt_len, uint32_t vocab_size)
{
    if (prompt_tokens == NULL || prompt_len == 0u) {
        return BM_ERR_ARG;
    }
    for (uint32_t i = 0u; i < prompt_len; i++) {
        if (prompt_tokens[i] >= vocab_size) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

bm_status bm_spec_decode_w4a16_generate(
    bm_spec_decode_w4a16 *spec, const bm_llm_w4a16_weights *draft_weights,
    const bm_llm_w4a16_kv_cache *draft_kv,
    const bm_llm_w4a16_weights *target_weights,
    const bm_llm_w4a16_kv_cache *target_kv, const uint32_t *prompt_tokens,
    uint32_t prompt_len, uint32_t max_new_tokens,
    const bm_llm_sample_params *sample, bm_llm_mode prefill_mode,
    uint32_t *out_tokens, bm_spec_decode_w4a16_stats *stats_out)
{
    if (spec == NULL || draft_weights == NULL || draft_kv == NULL ||
        draft_weights->layers == NULL || draft_kv->k == NULL ||
        draft_kv->v == NULL || target_weights == NULL || target_kv == NULL ||
        target_weights->layers == NULL || target_kv->k == NULL ||
        target_kv->v == NULL || out_tokens == NULL || max_new_tokens == 0u ||
        !valid_llm_mode(prefill_mode) || !valid_sample_params(sample)) {
        return BM_ERR_ARG;
    }
    bm_status st = validate_prompt(prompt_tokens, prompt_len,
                                   spec->desc.target.vocab_size);
    if (st != BM_OK) {
        return st;
    }
    const uint64_t total_kv =
        (uint64_t)prompt_len + (uint64_t)(max_new_tokens - 1u);
    if (total_kv > (uint64_t)spec->min_max_seq) {
        return BM_ERR_ARG;
    }

    const int greedy = (sample == NULL || sample->temperature == 0.0f);
    uint64_t rng = sample != NULL ? sample->seed : 0ull;
    const uint32_t v = spec->desc.target.vocab_size;
    bm_spec_decode_w4a16_stats stats = {0};

    pthread_mutex_lock(&spec->lock);
    st = prepare_locked(spec, prompt_len, (uint32_t)total_kv, prefill_mode,
                        NULL, 0u);
    if (st == BM_OK && !greedy) {
        st = ensure_stochastic_scratch(spec);
    }
    if (st != BM_OK) {
        pthread_mutex_unlock(&spec->lock);
        return st;
    }

    // 1. Prompt prefill on target (produces out_tokens[0]) and draft (when
    //    max_new_tokens > 1, populating draft KV [0..prompt_len-1])
    uint64_t t_pre0 = bm_cpu_now_ns();
    uint32_t first_tok = 0u;
    double g_pre_t = 0.0, g_pre_d = 0.0;
    if (greedy) {
        st = bm_llm_w4a16_forward(
            spec->target, target_weights, target_kv, prompt_tokens, prompt_len,
            0u, 1, NULL, &first_tok, prefill_mode,
            stats_out != NULL ? &g_pre_t : NULL);
    } else {
        st = bm_llm_w4a16_forward(
            spec->target, target_weights, target_kv, prompt_tokens, prompt_len,
            0u, 1, (__bridge void *)spec->sc_target_logits_shared, NULL,
            prefill_mode, stats_out != NULL ? &g_pre_t : NULL);
        if (st == BM_OK) {
            st = bm_llm_sample_f16(
                (const uint16_t *)spec->sc_target_logits_shared.contents, v,
                sample, &rng, &first_tok);
        }
    }
    if (st == BM_OK && max_new_tokens > 1u) {
        uint32_t dummy_tok = 0u;
        st = bm_llm_w4a16_forward(
            spec->draft, draft_weights, draft_kv, prompt_tokens, prompt_len, 0u,
            1, NULL, &dummy_tok, prefill_mode,
            stats_out != NULL ? &g_pre_d : NULL);
    }
    uint64_t t_pre1 = bm_cpu_now_ns();
    if (st != BM_OK) {
        pthread_mutex_unlock(&spec->lock);
        return st;
    }
    out_tokens[0] = first_tok;
    stats.prefill_ns = (double)(t_pre1 - t_pre0);
    stats.gpu_ns += g_pre_t + g_pre_d;

    // 2. Speculative decode loop
    bm_spec_decode_w4a16_step_state state = {
        .pos = prompt_len,
        .cur_token = first_tok,
        .draft_sync_token = 0u,
        .draft_needs_sync = 0,
        .cur_gamma = spec->desc.initial_gamma,
    };
    uint32_t generated = 1u;
    uint64_t t_dec0 = bm_cpu_now_ns();
    while (generated < max_new_tokens) {
        uint32_t remaining = max_new_tokens - generated;
        uint32_t eff_gamma = compute_eff_gamma(state.cur_gamma, remaining,
                                               spec->min_max_seq, state.pos);
        uint32_t n_acc = 0u, n_emit = 0u;
        double step_gns = 0.0;
        st = step_strided_locked(
            spec, draft_weights, draft_kv, target_weights, target_kv, &state,
            remaining, sample, &rng, NULL, out_tokens + generated, &n_acc,
            &n_emit, stats_out != NULL ? &step_gns : NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&spec->lock);
            return st;
        }
        generated += n_emit;
        stats.steps += 1u;
        stats.draft_tokens += eff_gamma;
        stats.accepted_tokens += n_acc;
        stats.emitted_tokens += n_emit;
        if (eff_gamma > 0u && n_acc == eff_gamma) {
            stats.bonus_tokens += 1u;
        }
        stats.gpu_ns += step_gns;
    }
    uint64_t t_dec1 = bm_cpu_now_ns();
    pthread_mutex_unlock(&spec->lock);

    stats.decode_ns = (max_new_tokens > 1u) ? (double)(t_dec1 - t_dec0) : 0.0;
    if (stats_out != NULL) {
        *stats_out = stats;
    }
    return BM_OK;
}

static bm_status paged_prefill_model_locked(
    bm_spec_decode_w4a16 *spec, bm_llm_w4a16 *llm,
    const bm_llm_w4a16_weights *weights, const bm_llm_w4a16_paged_kv_cache *kv,
    const bm_transformer_w4a16_paged_kv_desc *paged, uint32_t prompt_len,
    int want_logits, id<MTLBuffer> logits_dst, uint32_t *argmax_out,
    double *gpu_ns_out)
{
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [spec->queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        bm_llm_w4a16_paged_kv_cache kv_run = *kv;
        kv_run.seq_lens = (__bridge void *)spec->sc_target_sl;
        kv_run.pos_offsets = NULL;

        bm_transformer_w4a16_paged_kv_desc pd = *paged;
        for (uint32_t off = 0u; off < prompt_len;
             off += BM_SPEC_PAGED_MAX_SEQ_Q) {
            uint32_t chunk = prompt_len - off;
            if (chunk > BM_SPEC_PAGED_MAX_SEQ_Q) {
                chunk = BM_SPEC_PAGED_MAX_SEQ_Q;
            }
            int is_last = (off + chunk == prompt_len);

            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                return BM_ERR_METAL;
            }
            spec_chunk_params cp = {
                .offset = off,
                .count = chunk,
                .seq_len = off + chunk,
            };
            [enc setComputePipelineState:spec->p_prep_chunk];
            [enc setBuffer:spec->sc_prompt_tok offset:0 atIndex:0];
            [enc setBuffer:spec->sc_verify_tok offset:0 atIndex:1];
            [enc setBuffer:spec->sc_target_sl offset:0 atIndex:2];
            [enc setBytes:&cp length:sizeof cp atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
            [enc endEncoding];

            pd.seq_q = chunk;
            void *l_buf = (is_last && want_logits)
                              ? (__bridge void *)logits_dst
                              : NULL;
            void *a_buf =
                (is_last && want_logits)
                    ? NULL
                    : ((is_last && argmax_out != NULL)
                           ? (__bridge void *)spec->sc_argmax_shared
                           : (__bridge void *)spec->sc_dummy_argmax);
            bm_status st = bm_llm_w4a16_paged_forward_encode(
                llm, (__bridge void *)cb, weights, &kv_run,
                (__bridge void *)spec->sc_verify_tok, &pd, 1, l_buf, a_buf);
            if (st != BM_OK) {
                return st;
            }
        }

        bm_status st = encode_set_u32(
            spec, cb, (__bridge id<MTLBuffer>)kv->seq_lens, prompt_len);
        if (st != BM_OK) {
            return st;
        }
        st = wait_cb(spec, cb, gpu_ns_out);
        if (st != BM_OK) {
            return st;
        }
        if (argmax_out != NULL && !want_logits) {
            *argmax_out = *(const uint32_t *)spec->sc_argmax_shared.contents;
        }
    }
    return BM_OK;
}

bm_status bm_spec_decode_w4a16_paged_generate(
    bm_spec_decode_w4a16 *spec, const bm_llm_w4a16_weights *draft_weights,
    const bm_llm_w4a16_paged_kv_cache *draft_kv,
    const bm_transformer_w4a16_paged_kv_desc *draft_paged,
    const bm_llm_w4a16_weights *target_weights,
    const bm_llm_w4a16_paged_kv_cache *target_kv,
    const bm_transformer_w4a16_paged_kv_desc *target_paged,
    const uint32_t *prompt_tokens, uint32_t prompt_len, uint32_t max_new_tokens,
    const bm_llm_sample_params *sample, uint32_t *out_tokens,
    bm_spec_decode_w4a16_stats *stats_out)
{
    if (draft_weights == NULL || draft_kv == NULL ||
        draft_weights->layers == NULL || draft_kv->k_cache == NULL ||
        draft_kv->v_cache == NULL || target_weights == NULL ||
        target_kv == NULL || target_weights->layers == NULL ||
        target_kv->k_cache == NULL || target_kv->v_cache == NULL ||
        out_tokens == NULL || max_new_tokens == 0u ||
        !valid_sample_params(sample)) {
        return BM_ERR_ARG;
    }
    if (draft_kv->pos_offsets != NULL || target_kv->pos_offsets != NULL) {
        return BM_ERR_ARG;
    }
    if (!buf_ok(draft_kv->seq_lens, sizeof(uint32_t)) ||
        !buf_ok(target_kv->seq_lens, sizeof(uint32_t))) {
        return BM_ERR_ARG;
    }
    bm_status st = validate_paged_descs(spec, draft_paged, target_paged);
    if (st != BM_OK) {
        return st;
    }
    st = validate_prompt(prompt_tokens, prompt_len,
                         spec->desc.target.vocab_size);
    if (st != BM_OK) {
        return st;
    }
    const uint32_t min_kv =
        (draft_paged->max_seq_kv < target_paged->max_seq_kv)
            ? draft_paged->max_seq_kv
            : target_paged->max_seq_kv;
    const uint64_t total_kv =
        (uint64_t)prompt_len + (uint64_t)(max_new_tokens - 1u);
    if (total_kv > (uint64_t)min_kv) {
        return BM_ERR_ARG;
    }

    const int greedy = (sample == NULL || sample->temperature == 0.0f);
    uint64_t rng = sample != NULL ? sample->seed : 0ull;
    const uint32_t v = spec->desc.target.vocab_size;
    bm_spec_decode_w4a16_stats stats = {0};

    pthread_mutex_lock(&spec->lock);
    st = paged_prepare_locked(spec, draft_paged, target_paged, NULL, 0u);
    if (st == BM_OK) {
        // Pre-prepare prefill chunk sizes on both models
        uint32_t c_full = (prompt_len >= BM_SPEC_PAGED_MAX_SEQ_Q)
                              ? BM_SPEC_PAGED_MAX_SEQ_Q
                              : prompt_len;
        uint32_t c_rem = prompt_len % BM_SPEC_PAGED_MAX_SEQ_Q;
        bm_transformer_w4a16_paged_kv_desc dp = *draft_paged;
        bm_transformer_w4a16_paged_kv_desc tp = *target_paged;
        dp.seq_q = c_full;
        tp.seq_q = c_full;
        st = bm_llm_w4a16_paged_prepare(spec->draft, &dp, NULL, 0u);
        if (st == BM_OK) {
            st = bm_llm_w4a16_paged_prepare(spec->target, &tp, NULL, 0u);
        }
        if (st == BM_OK && c_rem > 0u && c_rem != c_full) {
            dp.seq_q = c_rem;
            tp.seq_q = c_rem;
            st = bm_llm_w4a16_paged_prepare(spec->draft, &dp, NULL, 0u);
            if (st == BM_OK) {
                st = bm_llm_w4a16_paged_prepare(spec->target, &tp, NULL, 0u);
            }
        }
    }
    if (st == BM_OK) {
        st = ensure_prompt_buf(spec, prompt_len);
    }
    if (st == BM_OK && !greedy) {
        st = ensure_stochastic_scratch(spec);
    }
    if (st != BM_OK) {
        pthread_mutex_unlock(&spec->lock);
        return st;
    }

    memcpy(spec->sc_prompt_tok.contents, prompt_tokens,
           (size_t)prompt_len * sizeof(uint32_t));

    // 1. Paged prompt prefill
    uint64_t t_pre0 = bm_cpu_now_ns();
    uint32_t first_tok = 0u;
    double g_pre_t = 0.0, g_pre_d = 0.0;
    st = paged_prefill_model_locked(
        spec, spec->target, target_weights, target_kv, target_paged, prompt_len,
        !greedy, !greedy ? spec->sc_target_logits_shared : nil,
        greedy ? &first_tok : NULL, stats_out != NULL ? &g_pre_t : NULL);
    if (st == BM_OK && !greedy) {
        st = bm_llm_sample_f16(
            (const uint16_t *)spec->sc_target_logits_shared.contents, v, sample,
            &rng, &first_tok);
    }
    if (st == BM_OK && max_new_tokens > 1u) {
        st = paged_prefill_model_locked(
            spec, spec->draft, draft_weights, draft_kv, draft_paged, prompt_len,
            0, nil, NULL, stats_out != NULL ? &g_pre_d : NULL);
    }
    uint64_t t_pre1 = bm_cpu_now_ns();
    if (st != BM_OK) {
        pthread_mutex_unlock(&spec->lock);
        return st;
    }
    out_tokens[0] = first_tok;
    stats.prefill_ns = (double)(t_pre1 - t_pre0);
    stats.gpu_ns += g_pre_t + g_pre_d;

    // 2. Paged speculative decode loop
    bm_spec_decode_w4a16_step_state state = {
        .pos = prompt_len,
        .cur_token = first_tok,
        .draft_sync_token = 0u,
        .draft_needs_sync = 0,
        .cur_gamma = spec->desc.initial_gamma,
    };
    uint32_t generated = 1u;
    uint64_t t_dec0 = bm_cpu_now_ns();
    while (generated < max_new_tokens) {
        uint32_t remaining = max_new_tokens - generated;
        uint32_t eff_gamma =
            compute_eff_gamma(state.cur_gamma, remaining, min_kv, state.pos);
        uint32_t n_acc = 0u, n_emit = 0u;
        double step_gns = 0.0;
        st = step_paged_locked(
            spec, draft_weights, draft_kv, draft_paged, target_weights,
            target_kv, target_paged, &state, remaining, sample, &rng, NULL,
            out_tokens + generated, &n_acc, &n_emit,
            stats_out != NULL ? &step_gns : NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&spec->lock);
            return st;
        }
        generated += n_emit;
        stats.steps += 1u;
        stats.draft_tokens += eff_gamma;
        stats.accepted_tokens += n_acc;
        stats.emitted_tokens += n_emit;
        if (eff_gamma > 0u && n_acc == eff_gamma) {
            stats.bonus_tokens += 1u;
        }
        stats.gpu_ns += step_gns;
    }
    uint64_t t_dec1 = bm_cpu_now_ns();
    pthread_mutex_unlock(&spec->lock);

    stats.decode_ns = (max_new_tokens > 1u) ? (double)(t_dec1 - t_dec0) : 0.0;
    if (stats_out != NULL) {
        *stats_out = stats;
    }
    return BM_OK;
}
