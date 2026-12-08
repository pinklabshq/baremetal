// SPDX-License-Identifier: Apache-2.0
#include <metal_stdlib>
using namespace metal;

kernel void bm_stream_fill(device float4 *x [[buffer(0)]],
                           constant float &value [[buffer(1)]],
                           uint i [[thread_position_in_grid]])
{
    x[i] = float4(value);
}

kernel void bm_stream_copy(device float4 *a [[buffer(0)]],
                           device float4 *b [[buffer(1)]],
                           device float4 *c [[buffer(2)]],
                           constant float &s [[buffer(3)]],
                           uint i [[thread_position_in_grid]])
{
    c[i] = a[i];
}

kernel void bm_stream_scale(device float4 *a [[buffer(0)]],
                            device float4 *b [[buffer(1)]],
                            device float4 *c [[buffer(2)]],
                            constant float &s [[buffer(3)]],
                            uint i [[thread_position_in_grid]])
{
    b[i] = s * c[i];
}

kernel void bm_stream_add(device float4 *a [[buffer(0)]],
                          device float4 *b [[buffer(1)]],
                          device float4 *c [[buffer(2)]],
                          constant float &s [[buffer(3)]],
                          uint i [[thread_position_in_grid]])
{
    c[i] = a[i] + b[i];
}

kernel void bm_stream_triad(device float4 *a [[buffer(0)]],
                            device float4 *b [[buffer(1)]],
                            device float4 *c [[buffer(2)]],
                            constant float &s [[buffer(3)]],
                            uint i [[thread_position_in_grid]])
{
    a[i] = b[i] + s * c[i];
}
