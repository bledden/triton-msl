"""A shader never declares, inside a function, a variable with the name of one of its parameters.

Kernel arguments keep their source names in the shader. The lowerer names its own temporaries
``prefix_N`` (``r_6``, ``k_3``, ``mask_4``, ...), and a declaration in a nested block legally
shadows a parameter: ``for (int k_3 = ...)`` made every later ``k_3`` the loop counter, and
``int r_6 = r_5 * r_6;`` read the new variable in its own initialiser. Numbered temporaries now
step aside for an argument of the same name, and every emitted shader is checked: a function
that redeclares one of its parameters is refused. Device-free: nothing is launched.
"""

import importlib.util
import re
import tempfile
from pathlib import Path

import pytest
import torch
import triton
import triton.language as tl
from triton._C.libtriton import ir
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from triton_msl.backend.compiler import MetalBackend
from triton_msl.codegen._parameter_shadow import redeclared_parameters
from triton_msl.codegen.msl_emitter import emit_msl
from triton_msl.errors import MetalNonRecoverableError


def _shader(kernel, signature):
    backend = MetalBackend(GPUTarget("metal", "apple-m4", 32))
    options = backend.parse_options({"num_warps": 4})
    context = ir.context()
    ir.load_dialects(context)
    module = ASTSource(kernel, signature, {}).make_ir(
        backend.target, options, backend.get_codegen_implementation(options), backend.get_module_map(), context
    )
    module = backend.make_ttgir(backend.make_ttir(module, {}, options), {}, options)
    return emit_msl(module, {}, options)


_TYPES = r"(?:u?int|u?long|u?short|u?char|float|half|bool)"


def _declares(text, name):
    """An independent, cruder reading than the product's: a typed declaration or a for header."""
    body = text[text.index("{") :]
    return bool(re.search(rf"\b{_TYPES}\s*\*?\s+\*?{re.escape(name)}\s*(?:=|;|\[)", body))


_SOURCES = tempfile.TemporaryDirectory(prefix="argument-names-")
_COUNT = [0]


def _defined(source):
    """Triton reads a kernel's source from its file, so each generated kernel gets one."""
    _COUNT[0] += 1
    path = Path(_SOURCES.name) / f"generated_{_COUNT[0]}.py"
    path.write_text("import triton\nimport triton.language as tl\n" + source)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.kernel


def _loop_adds_argument(name):
    source = f"""
@triton.jit
def kernel(OUT, {name}, n):
    acc = 0
    for i in range(n):
        acc += {name}
    tl.store(OUT, acc)
"""
    return _defined(source), {"OUT": "*i32", name: "i32", "n": "i32"}


def _loop_scales_by_argument(name):
    source = f"""
@triton.jit
def kernel(OUT, {name}, n):
    acc = 0
    for i in range(n):
        acc += 3
        acc = acc * {name}
    tl.store(OUT, acc)
"""
    return _defined(source), {"OUT": "*i32", name: "i32", "n": "i32"}


def _if_result_times_argument(name):
    source = f"""
@triton.jit
def kernel(COND, OUT, {name}, n):
    c = tl.load(COND)
    acc = 1
    for i in range(n):
        v = 0
        if c > i:
            v = tl.load(COND + i)
        acc += v * {name}
    tl.store(OUT, acc)
"""
    return _defined(source), {"COND": "*i32", "OUT": "*i32", name: "i32", "n": "i32"}


def _pointer_argument_in_loop(name):
    source = f"""
@triton.jit
def kernel(X, {name}, n):
    p = X
    acc = 0.0
    for i in range(n):
        acc += tl.load(p)
        p += 1
        tl.store({name} + i, acc)
"""
    return _defined(source), {"X": "*fp32", name: "*fp32", "n": "i32"}


BUILDERS = {
    "adds": _loop_adds_argument,
    "scales": _loop_scales_by_argument,
    "if-result": _if_result_times_argument,
    "pointer": _pointer_argument_in_loop,
}
PREFIXES = ("r", "k", "iter", "c", "mask", "val", "ptr", "next_ptr", "ifr", "acc", "v")


@pytest.mark.parametrize("form", BUILDERS)
@pytest.mark.parametrize("prefix", PREFIXES)
def test_no_numbered_temporary_takes_an_arguments_name(form, prefix):
    """Every ``prefix_N`` the kernel could meet: the shader keeps the argument, or the compile refuses."""
    for number in range(12):
        name = f"{prefix}_{number}"
        kernel, signature = BUILDERS[form](name)
        try:
            text = _shader(kernel, signature)
        except MetalNonRecoverableError as refusal:
            assert name in str(refusal)
            continue
        assert not _declares(text, name), f"{name} is redeclared:\n{text}"
        assert redeclared_parameters(text) == []


@pytest.mark.parametrize("name", ["pid", "tid", "lid"])
def test_a_source_argument_cannot_duplicate_a_builtin_parameter(name):
    kernel, signature = _loop_scales_by_argument(name)
    with pytest.raises(MetalNonRecoverableError, match=f"argument '{name}'"):
        _shader(kernel, signature)


def test_the_loop_counter_no_longer_replaces_the_argument_it_adds():
    kernel, signature = _loop_adds_argument("k_3")
    text = _shader(kernel, signature)
    assert "for (int k_3 " not in text
    assert re.search(r"\(k_3\)\)", text), text


def test_a_product_with_the_argument_no_longer_reads_itself():
    kernel, signature = _loop_scales_by_argument("r_6")
    text = _shader(kernel, signature)
    assert not re.search(r"int r_6 = ", text)


@triton.jit(noinline=True)
def _helper(k_3, n):
    acc = 0
    for i in range(n):
        acc += k_3
    return acc


@triton.jit
def _caller(OUT, x, n):
    tl.store(OUT, _helper(x, n))


def test_a_called_function_keeps_its_own_parameter():
    try:
        text = _shader(_caller, {"OUT": "*i32", "x": "i32", "n": "i32"})
    except MetalNonRecoverableError as refusal:
        assert "k_3" in str(refusal)
        return
    assert "for (int k_3 " not in text
    assert redeclared_parameters(text) == []


CLEAN = """
#include <metal_stdlib>
using namespace metal;
struct Pair { int n; float x; };
static inline int helper(int k_3, int n) {
    int acc = 0;
    for (int k_4 = 0; k_4 < n; k_4 += 1) { acc += k_3 * n; }
    return acc;  // int n; in a comment
}
kernel void body(device float* X [[buffer(0)]], const device int& n [[buffer(1)]], uint lid [[thread_index_in_threadgroup]]) {
    float r_0 = X[lid] * n;
    if (r_0 > (float)n) { X[lid] = float(n) * r_0; }
    return;
}
"""


def test_the_check_accepts_uses_casts_products_and_comments():
    assert redeclared_parameters(CLEAN) == []


@pytest.mark.parametrize(
    "statement, name",
    [
        ("for (int k_3 = 0; k_3 < n; k_3 += 1) { acc += k_3; }", "k_3"),
        ("{ int n = (int)((uint)(acc) * (uint)(n)); acc = n; }", "n"),
        ("{ volatile device float* k_3; }", "k_3"),
        ("{ Pair n; }", "n"),
        ("{ float k_3[4]; }", "k_3"),
        ("{ int acc2 = 0, n = 1; acc += acc2 + n; }", "n"),
    ],
)
def test_the_check_finds_a_declaration_of_a_parameter(statement, name):
    text = CLEAN.replace("    return acc;", f"    {statement}\n    return acc;")
    assert redeclared_parameters(text) == [("helper", name)]


def test_a_shader_that_redeclares_a_parameter_is_refused_at_emission(monkeypatch):
    import triton_msl.codegen.msl_emitter as emitter

    shadowed = CLEAN.replace("    return acc;", "    { int n = 2; acc += n; }\n    return acc;")
    monkeypatch.setattr(emitter, "_emit_msl", lambda *arguments: shadowed)
    with pytest.raises(MetalNonRecoverableError, match="argument 'n'"):
        emitter.emit_msl(None, {}, None)


needs_device = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs the Metal device")


def _launched(kernel, *arguments):
    out = torch.full((1,), -77, dtype=torch.int32, device="mps")
    kernel[(1,)](*[out if argument is None else argument for argument in arguments])
    torch.mps.synchronize()
    return out.item()


@needs_device
def test_on_the_device_the_sum_adds_the_argument_not_the_loop_counter():
    kernel, _ = _loop_adds_argument("k_3")
    assert _launched(kernel, None, 5, 7) == 35  # the counter's own sum would be 21


@needs_device
def test_on_the_device_the_product_is_by_the_argument():
    kernel, _ = _loop_scales_by_argument("r_6")
    expected = 0
    for _ in range(4):
        expected = (expected + 3) * 2
    assert _launched(kernel, None, 2, 4) == expected == 90


@needs_device
def test_on_the_device_an_if_result_is_multiplied_by_the_argument():
    kernel, _ = _if_result_times_argument("ifr_6")
    cond = torch.tensor([3, 10, 20, 30, 40], dtype=torch.int32, device="mps")
    # rows 0..2 take the branch (c = 3 > i) and add COND[i] * 4; rows 3, 4 add 0
    assert _launched(kernel, cond, None, 4, 5) == 1 + (3 + 10 + 20) * 4


@needs_device
def test_on_the_device_a_called_function_adds_its_parameter():
    assert _launched(_caller, None, 5, 7) == 35
