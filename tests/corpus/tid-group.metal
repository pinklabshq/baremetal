// SPDX-License-Identifier: Apache-2.0
#include <metal_stdlib>
using namespace metal;

#define TYPE float
#define OP fadd
#define K 1.0f
#define LIVE 1
#define BUF x
#define OFF 0
#define POS thread_position_in_threadgroup

#define fadd(u, w) ((TYPE)((u) + (w)))
#define fsub(u, w) ((TYPE)((u) - (w)))
#define fmul(u, w) ((TYPE)((u) * (w)))
#define ffma(u, w) ((TYPE)metal::fma((float)(u), (float)(w), a))
#define fmin(u, w) ((TYPE)metal::min((float)(u), (float)(w)))
#define fmax(u, w) ((TYPE)metal::max((float)(u), (float)(w)))
#define fneg(u, w) ((TYPE)(-(float)(u)))
#define fabsv(u, w) ((TYPE)metal::fabs((float)(u)))
#define iadd(u, w) ((TYPE)(int)((uint)(int)(u) + (uint)(int)(w)))
#define imul(u, w) ((TYPE)(int)((uint)(int)(u) * (uint)(int)(w)))
#define ishl(u, w) ((TYPE)(int)((uint)(int)(u) << ((uint)(int)(w) & 7u)))

kernel void base(device TYPE *out [[buffer(0)]],
                 const device TYPE *x [[buffer(1)]],
                 const device TYPE *y [[buffer(2)]],
                 constant float &a [[buffer(3)]],
                 uint i [[POS]])
{
    TYPE v[LIVE];
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < LIVE; ++j) {
        v[j] = BUF[i + OFF + j];
    }
    TYPE acc = OP(v[0], (TYPE)K * y[i]);
    _Pragma("clang loop unroll(full)")
    for (int j = 1; j < LIVE; ++j) {
        acc = OP(acc, v[j]);
    }
    _Pragma("clang loop unroll(full)")
    for (int j = LIVE - 1; j > 0; --j) {
        acc = OP(acc, v[j]);
    }
    out[i] = acc;
}
