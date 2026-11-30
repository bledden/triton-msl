"""The shader text of a kernel is the same every time the kernel is lowered.

An ``scf.if`` that yields a value is lowered to a variable declared before the branch. The
variable was named after the MLIR value's id, which is the address of the value in this process,
so the same kernel gave a different shader text, and a different source hash, on every lowering.
The compiled-library cache is keyed on that hash. Device-free: nothing is launched.
"""

import re

import triton
import triton.language as tl
from triton._C.libtriton import ir
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from triton_msl.backend.compiler import MetalBackend
from triton_msl.codegen.msl_emitter import emit_msl


@triton.jit
def _if_yields_an_integer(COND, OUT):
    c = tl.load(COND)
    acc = 1
    if c > 0:
        for _ in range(10):
            acc += 3
    tl.store(OUT, acc)


@triton.jit
def _if_yields_a_pointer(X, Y, OUT, flag):
    base = X
    if flag > 0:
        base = Y + tl.load(OUT)  # a load is not speculated, so the branch stays an scf.if
    tl.store(X + tl.arange(0, 8), tl.load(base + tl.arange(0, 8)))


@triton.jit
def _if_with_numbered_output(COND, ifr_6):
    condition = tl.load(COND)
    value = 1
    if condition > 0:
        for _ in range(10):
            value += 3
    tl.store(ifr_6, value)


SIGNATURES = {
    _if_with_numbered_output: {"COND": "*i32", "ifr_6": "*i32"},
    _if_yields_an_integer: {"COND": "*i32", "OUT": "*i32"},
    _if_yields_a_pointer: {"X": "*fp32", "Y": "*fp32", "OUT": "*i32", "flag": "i32"},
}


def _shader(kernel):
    backend = MetalBackend(GPUTarget("metal", "apple-m4", 32))
    options = backend.parse_options({"num_warps": 4})
    context = ir.context()
    ir.load_dialects(context)
    module = ASTSource(kernel, SIGNATURES[kernel], {}).make_ir(
        backend.target, options, backend.get_codegen_implementation(options), backend.get_module_map(), context
    )
    module = backend.make_ttgir(backend.make_ttir(module, {}, options), {}, options)
    return emit_msl(module, {}, options), (context, module)


def _lowered_twice(kernel):
    # Both modules stay alive, so the second one's values cannot sit at the first one's addresses.
    first, keep_first = _shader(kernel)
    second, keep_second = _shader(kernel)
    del keep_first, keep_second
    return first, second


def test_an_if_that_yields_an_integer_lowers_to_the_same_text_twice():
    first, second = _lowered_twice(_if_yields_an_integer)
    assert "ifr_" in first, "the kernel no longer lowers through a result-bearing scf.if"
    assert first == second


def test_an_if_that_yields_a_pointer_lowers_to_the_same_text_twice():
    first, second = _lowered_twice(_if_yields_a_pointer)
    assert "ifr_" in first, "the kernel no longer lowers through a result-bearing scf.if"
    assert first == second


def test_no_identifier_of_either_shader_is_address_sized():
    for kernel in SIGNATURES:
        text, _ = _shader(kernel)
        assert not re.findall(r"_\d{7,}", text)


def test_numbered_if_result_cannot_shadow_the_output_argument():
    first, second = _lowered_twice(_if_with_numbered_output)
    assert first == second
    result = re.search(r"^\s*int (ifr_\w+);$", first, re.MULTILINE)
    assert result is not None
    assert result[1] != "ifr_6"
    assert f"ifr_6[0] = {result[1]};" in first
