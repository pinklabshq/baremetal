// SPDX-License-Identifier: Apache-2.0
#include <metal_stdlib>
using namespace metal;

kernel void base(device float *out [[buffer(0)]],
                 const device float *x [[buffer(1)]],
                 const device float *y [[buffer(2)]],
                 constant float &a [[buffer(3)]],
                 uint i [[thread_position_in_grid]],
                 uint lid [[thread_position_in_threadgroup]])
{
    out[i] = (float)lid;
}
