// SPDX-License-Identifier: Apache-2.0
#include <arm_sme.h>

#include "sme_peak.h"

// Groups of four streaming vectors, 64 floats at a 512-bit vector length.
#define GROUP_FLOATS 64u

uint64_t bm_sme_peak_fmas_per_iter(bm_sme_peak_kind kind)
{
    switch (kind) {
    case BM_SME_PEAK_FMOPA_F32:
        return 8u * 16u * 16u;
    case BM_SME_PEAK_FMOPA_F16:
    case BM_SME_PEAK_FMOPA_BF16:
        return 8u * 16u * 16u * 2u;
    case BM_SME_PEAK_VFMA:
        return 12u * 16u;
    case BM_SME_PEAK_ZAFMA:
        return 8u * 64u;
    case BM_SME_PEAK_KIND_COUNT:
        break;
    }
    return 0;
}

// Eight outer products per iteration over the given tiles, so one, two or four
// accumulators carry the dependency chain.
#define MOPA8(op, t0, t1, t2, t3, zn, zm)                                       \
    do {                                                                       \
        op(t0, p, p, zn, zm);                                                  \
        op(t1, p, p, zn, zm);                                                  \
        op(t2, p, p, zn, zm);                                                  \
        op(t3, p, p, zn, zm);                                                  \
        op(t0, p, p, zm, zn);                                                  \
        op(t1, p, p, zm, zn);                                                  \
        op(t2, p, p, zm, zn);                                                  \
        op(t3, p, p, zm, zn);                                                  \
    } while (0)

#define MOPA_LOOP(op, zn, zm)                                                  \
    do {                                                                       \
        if (tiles >= 4) {                                                      \
            for (uint64_t i = 0; i < iters; i++) MOPA8(op, 0, 1, 2, 3, zn, zm); \
        } else if (tiles == 2) {                                               \
            for (uint64_t i = 0; i < iters; i++) MOPA8(op, 0, 1, 0, 1, zn, zm); \
        } else {                                                               \
            for (uint64_t i = 0; i < iters; i++) MOPA8(op, 0, 0, 0, 0, zn, zm); \
        }                                                                      \
    } while (0)

__arm_locally_streaming __arm_new("za")
static float peak_fmopa(bm_sme_peak_kind kind, uint32_t tiles, uint64_t iters)
{
    const svbool_t p = svptrue_b32();
    svzero_za();
    if (kind == BM_SME_PEAK_FMOPA_F32) {
        const svfloat32_t zn = svdup_f32(1.0e-6f);
        const svfloat32_t zm = svdup_f32(2.0e-6f);
        MOPA_LOOP(svmopa_za32_f32_m, zn, zm);
    } else if (kind == BM_SME_PEAK_FMOPA_F16) {
        const svfloat16_t zn = svdup_f16((float16_t)1.0e-3f);
        const svfloat16_t zm = svdup_f16((float16_t)2.0e-3f);
        MOPA_LOOP(svmopa_za32_f16_m, zn, zm);
    } else {
        const svbfloat16_t zn = svreinterpret_bf16_u16(svdup_u16(0x3a83));
        const svbfloat16_t zm = svreinterpret_bf16_u16(svdup_u16(0x3b03));
        MOPA_LOOP(svmopa_za32_bf16_m, zn, zm);
    }
    float row[16];
    svst1_hor_za32(0, 0, p, row);
    return row[0];
}

__arm_locally_streaming
static float peak_vfma(uint64_t iters)
{
    const svbool_t p = svptrue_b32();
    const svfloat32_t x = svdup_f32(1.0e-6f);
    const svfloat32_t y = svdup_f32(0.999999f);
    svfloat32_t a0 = svdup_f32(0.0f), a1 = a0, a2 = a0, a3 = a0, a4 = a0,
                a5 = a0, a6 = a0, a7 = a0, a8 = a0, a9 = a0, a10 = a0, a11 = a0;
    for (uint64_t i = 0; i < iters; i++) {
        a0 = svmla_f32_x(p, a0, x, y);
        a1 = svmla_f32_x(p, a1, x, y);
        a2 = svmla_f32_x(p, a2, x, y);
        a3 = svmla_f32_x(p, a3, x, y);
        a4 = svmla_f32_x(p, a4, x, y);
        a5 = svmla_f32_x(p, a5, x, y);
        a6 = svmla_f32_x(p, a6, x, y);
        a7 = svmla_f32_x(p, a7, x, y);
        a8 = svmla_f32_x(p, a8, x, y);
        a9 = svmla_f32_x(p, a9, x, y);
        a10 = svmla_f32_x(p, a10, x, y);
        a11 = svmla_f32_x(p, a11, x, y);
    }
    a0 = svadd_f32_x(p, svadd_f32_x(p, svadd_f32_x(p, a0, a1),
                                    svadd_f32_x(p, a2, a3)),
                     svadd_f32_x(p, svadd_f32_x(p, a4, a5),
                                 svadd_f32_x(p, a6, a7)));
    a8 = svadd_f32_x(p, svadd_f32_x(p, a8, a9), svadd_f32_x(p, a10, a11));
    return svaddv_f32(p, svadd_f32_x(p, a0, a8));
}

__arm_locally_streaming __arm_new("za")
static float peak_zafma(uint64_t iters)
{
    svzero_za();
    const svfloat32x4_t x = svcreate4(svdup_f32(1.0e-6f), svdup_f32(2.0e-6f),
                                      svdup_f32(3.0e-6f), svdup_f32(4.0e-6f));
    const svfloat32x4_t y = svcreate4(svdup_f32(0.5f), svdup_f32(0.25f),
                                      svdup_f32(0.125f), svdup_f32(0.0625f));
    for (uint64_t i = 0; i < iters; i++) {
        svmla_za32_f32_vg1x4(0, x, y);
        svmla_za32_f32_vg1x4(1, x, y);
        svmla_za32_f32_vg1x4(2, x, y);
        svmla_za32_f32_vg1x4(3, x, y);
        svmla_za32_f32_vg1x4(4, x, y);
        svmla_za32_f32_vg1x4(5, x, y);
        svmla_za32_f32_vg1x4(6, x, y);
        svmla_za32_f32_vg1x4(7, x, y);
    }
    return svaddv_f32(svptrue_b32(), svget4(svread_za32_f32_vg1x4(0), 0));
}

uint64_t bm_sme_peak_run(bm_sme_peak_kind kind, uint32_t tiles,
                         uint64_t iters, float *sink)
{
    float value;
    switch (kind) {
    case BM_SME_PEAK_FMOPA_F32:
    case BM_SME_PEAK_FMOPA_F16:
    case BM_SME_PEAK_FMOPA_BF16:
        value = peak_fmopa(kind, tiles, iters);
        break;
    case BM_SME_PEAK_VFMA:
        value = peak_vfma(iters);
        break;
    case BM_SME_PEAK_ZAFMA:
        value = peak_zafma(iters);
        break;
    default:
        return 0;
    }
    if (sink != NULL) {
        *sink = value;
    }
    return iters * bm_sme_peak_fmas_per_iter(kind);
}

__arm_locally_streaming __arm_new("za")
static float peak_load(const float *buf, size_t floats, uint32_t passes)
{
    svzero_za();
    const svcount_t all = svptrue_c32();
    for (uint32_t pass = 0; pass < passes; pass++) {
        for (size_t i = 0; i < floats; i += 2u * GROUP_FLOATS) {
            svadd_za32_f32_vg1x4(0, svld1_f32_x4(all, buf + i));
            svadd_za32_f32_vg1x4(1, svld1_f32_x4(all, buf + i + 64));
        }
    }
    return svaddv_f32(svptrue_b32(), svget4(svread_za32_f32_vg1x4(0), 0));
}

uint64_t bm_sme_peak_load(const float *buf, size_t bytes, uint32_t passes,
                          float *sink)
{
    const size_t floats = bytes / sizeof(float) / 128u * 128u;
    const float value = peak_load(buf, floats, passes);
    if (sink != NULL) {
        *sink = value;
    }
    return (uint64_t)floats * sizeof(float) * passes;
}

__arm_locally_streaming void bm_sme_enter_exit(void)
{
}

__arm_locally_streaming __arm_new("za") void bm_sme_enter_exit_za(void)
{
    svzero_za();
}
