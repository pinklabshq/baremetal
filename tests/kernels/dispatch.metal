// SPDX-License-Identifier: Apache-2.0
#include <metal_stdlib>
using namespace metal;

kernel void bm_empty()
{
}

kernel void bm_count(device atomic_uint *counter [[buffer(0)]],
                     uint index [[thread_position_in_grid]])
{
    if (index == 0) {
        atomic_fetch_add_explicit(counter, 1, memory_order_relaxed);
    }
}
