// SPDX-License-Identifier: MIT
#include <metal_stdlib>
using namespace metal;

// One buffer of each element width, read and written at the thread's index, as MPS's half kernels do
// (packed vectors). Bound at any byte offset, an access finds its own address rounded down to its width.
kernel void offset_copies(device const uchar* a [[buffer(0)]], device const ushort* b [[buffer(1)]],
                          device const packed_ushort4* c [[buffer(2)]], device const uint* d [[buffer(3)]],
                          device uchar* oa [[buffer(4)]], device ushort* ob [[buffer(5)]],
                          device packed_ushort4* oc [[buffer(6)]], device uint* od [[buffer(7)]],
                          uint i [[thread_position_in_grid]])
{
    oa[i] = a[i];
    ob[i] = b[i];
    oc[i] = c[i];
    od[i] = d[i];
}

// The same through slots that are read and written, whose addresses come from the root table.
kernel void offset_updates(device uchar* a [[buffer(0)]], device ushort* b [[buffer(1)]],
                           device packed_ushort4* c [[buffer(2)]], device uint* d [[buffer(3)]],
                           device atomic_uint* e [[buffer(4)]], uint i [[thread_position_in_grid]])
{
    a[i] += 1;
    b[i] += 1;
    c[i] = ushort4(c[i]) + 1;
    d[i] += 1;
    atomic_fetch_add_explicit(e + i, 1, memory_order_relaxed);
}
