// SPDX-License-Identifier: Apache-2.0
kernel void grow(device const float *x [[buffer(0)]],
                 device float *out [[buffer(1)]],
                 uint i [[thread_position_in_grid]])
{
    out[i] = x[i];
}
