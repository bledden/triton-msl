"""Does this device multiply two SIMD-group matrix fragments cell by cell?

The dense attention shader multiplies its float32 accumulator by each row's alpha in
registers: ``o.thread_elements() *= coeff.thread_elements()``, where ``coeff`` is a
fragment of the accumulator's own type loaded from a tile that holds each row's alpha in
all eight columns. That is the right product only if both fragments keep a matrix cell in
the same thread's same element. Apple's compiler header gives every fragment of a type one
storage vector, and the compiler on the machines this was developed on lowers the product
to one multiply of two whole 8x8 values; the Metal Shading Language specification leaves
the mapping of cells to threads unspecified and does not describe ``thread_elements``.

So the route asks this module before it emits that form. Once in a process, a small kernel
builds accumulators the three ways the attention shader does (a product of float32
fragments, a product of float16 fragments, the diagonal constructor), multiplies each in
place by a coefficient fragment loaded from threadgroup memory at a row offset, and stores
them. Every cell must be the float32 product of that cell and its coefficient, bit for bit,
over ordinary values, zeros of both signs, very small and very large values, infinities
and NaN. Anything else,
including no device or a shader that does not compile, answers False, and the shader keeps
its round trip through scratch.
"""

import struct

_answer = None

_KERNEL = """#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
kernel void fragment_product_probe(
    device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
    device const float* c [[buffer(2)]], device float* out [[buffer(3)]],
    uint lid [[thread_index_in_threadgroup]]
) {
    threadgroup float tg_c[128];
    threadgroup half tg_a[64], tg_b[64];
    for (uint e = lid; e < 64u; e += 32u) {
        tg_c[64u + e] = c[e]; tg_c[e] = -1.0f;
        tg_a[e] = half(a[e]); tg_b[e] = half(b[e]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 af, bf, from_float(0.0f), from_half(0.0f), diagonal(3.0f), coeff;
    simdgroup_half8x8 ah, bh;
    simdgroup_load(af, a, 8u); simdgroup_load(bf, b, 8u);
    simdgroup_load(ah, tg_a, 8u); simdgroup_load(bh, tg_b, 8u);
    simdgroup_multiply_accumulate(from_float, af, bf, from_float);
    simdgroup_multiply_accumulate(from_half, ah, bh, from_half);
    simdgroup_load(coeff, tg_c + 64u, 8u);
    from_float.thread_elements() *= coeff.thread_elements();
    from_half.thread_elements() *= coeff.thread_elements();
    diagonal.thread_elements() *= coeff.thread_elements();
    simdgroup_store(from_float, out, 8u);
    simdgroup_store(from_half, out + 64u, 8u);
    simdgroup_store(diagonal, out + 128u, 8u);
}
"""


def _f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _fixture():
    """(a, b, exact a @ b, coefficients): small integers, so the matrix product has one value."""
    a = [float((3 * r + 5 * c) % 7 - 3) for r in range(8) for c in range(8)]
    b = [float((2 * r + c) % 5 - 2) for r in range(8) for c in range(8)]
    ab = [sum(a[r * 8 + k] * b[k * 8 + c] for k in range(8)) for r in range(8) for c in range(8)]
    # No subnormals: the device flushes them to zero, in the scratch form as much as in this one.
    special = [float("inf"), float("-inf"), float("nan"), 0.0, -0.0, 1e-30, -1e-30, 3.0e38]
    # A different coefficient in every cell: a product paired with any other cell's shows.
    coeff = [_f32(0.37 + 0.011 * i) * (-1.0 if i % 3 == 0 else 1.0) for i in range(64)]
    for i, value in enumerate(special):
        coeff[(9 * i + i % 2) % 64] = _f32(value)
    return a, b, ab, coeff


def _bits(x):
    return struct.pack("<f", x)


def _same(got, want):
    if want != want:
        return got != got
    return _bits(got) == _bits(want)


def _probe():
    import torch

    if not (torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")):
        return False
    a, b, ab, coeff = _fixture()
    kernel = torch.mps.compile_shader(_KERNEL).fragment_product_probe
    dev = [torch.tensor(x, dtype=torch.float32, device="mps") for x in (a, b, coeff)]
    out = torch.full((193,), -17.0, dtype=torch.float32, device="mps")
    kernel(*dev, out, threads=(32, 1, 1), group_size=(32, 1, 1))
    torch.mps.synchronize()
    got = out.cpu().tolist()
    if got[192] != -17.0:
        return False
    diagonal = [3.0 if i // 8 == i % 8 else 0.0 for i in range(64)]
    for offset, values in ((0, ab), (64, ab), (128, diagonal)):
        for i in range(64):
            want = torch.tensor(values[i], dtype=torch.float32) * torch.tensor(coeff[i], dtype=torch.float32)
            if not _same(got[offset + i], want.item()):
                return False
    return True


def fragment_product_is_cellwise():
    """True when this process has seen the device multiply fragments cell by cell."""
    global _answer
    if _answer is None:
        try:
            _answer = bool(_probe())
        except Exception:  # noqa: BLE001 - any failure keeps the scratch form
            _answer = False
    return _answer
