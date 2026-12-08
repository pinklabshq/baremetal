// SPDX-License-Identifier: Apache-2.0
kernel void scale(device float *a [[buffer(0)]],
                  uint i [[thread_position_in_grid]])
{
    a[i] = a[i] * 3.14159f + 2.71828f;
}
