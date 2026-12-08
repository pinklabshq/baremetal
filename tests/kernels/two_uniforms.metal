// SPDX-License-Identifier: Apache-2.0
#include <metal_stdlib>
using namespace metal;

kernel void base(device float *out [[buffer(0)]],
                 const device float *x [[buffer(1)]],
                 device float *y [[buffer(2)]],
                 constant float &a [[buffer(3)]],
                 constant float &b [[buffer(4)]],
                 uint i [[thread_position_in_grid]])
{
    float addend = y[i];
    y[i] = b;
    out[i] = fma(a, x[i], addend);
}
