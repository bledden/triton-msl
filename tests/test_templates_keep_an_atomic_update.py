"""A kernel a template replaces keeps its atomic updates, or is refused.

A template replaces a recognised kernel wholesale and emits its own loads and stores. The
quantized matrix and vector products and three shape templates looked at a kernel's loads
and stores and not at its atomic updates: the same kernel with one ``tl.atomic_add`` after
its store lowered to the same shader, byte for byte, and the update was gone (found by a
sweep of every template route after the backward attention makers dropped one).

Each kernel below is one an existing test shows a template takes, with one atomic update
added. On the CPU, it has to be refused, or lowered to a shader that performs the update.
"""

import numpy as np
import pytest
import torch
import triton
import triton.language as tl

import tests.test_quant_unmasked_tail as quant
import tests.test_template_symbol_hygiene as shapes
from tests.test_fa_bwd_routing import _build_lowerer
from triton_msl.errors import MetalNonRecoverableError


def _quant(kernel, weight, constants, update):
    signature = {
        name: (weight if name == "w_ptr" else "*fp32") if name.endswith("_ptr") else "i32"
        for name in kernel.arg_names
        if name not in constants
    }
    return kernel, signature, constants, update


BLOCKS = dict(BM=32, BN=32, BK=32)
CASES = {
    "int8_gemm_kn": _quant(quant._gemm8, "*i8", dict(BLOCKS, sak=1, swn=1, scn=1), "tl.atomic_add(c_ptrs, acc)"),
    "int8_gemm_nk": _quant(
        quant._gemm8_nk, "*i8", BLOCKS, "tl.atomic_add(c_ptr + offs_m[:, None] * scm + offs_n[None, :], acc)"
    ),
    "int8_gemm_per_group": _quant(
        quant._pergroup8, "*i8", dict(BLOCKS, G=32), "tl.atomic_add(c_ptr + om[:, None] * scm + on[None, :] * scn, acc)"
    ),
    "int8_gemm_symmetric": _quant(
        quant._sym8, "*i8", BLOCKS, "tl.atomic_add(c_ptr + om[:, None] * scm + on[None, :] * scn, acc)"
    ),
    "int4_gemm_per_group": _quant(
        quant._pergroup4, "*u8", dict(BLOCKS, G=32), "tl.atomic_add(c_ptr + rm[:, None] * scm + rn[None, :] * scn, acc)"
    ),
    "int8_gemv": _quant(quant._gemv8, "*i8", dict(BN=32, BK=32, swk=1), "tl.atomic_add(o_ptr + offs_n, acc)"),
    "int8_gemv_scale_in_the_reduce": _quant(
        quant._gemv8_inreduce, "*i8", dict(BN=32, BK=32, swk=1), "tl.atomic_add(o_ptr + offs_n, acc)"
    ),
    "int4_gemv": _quant(quant._gemv4, "*u8", dict(BN=32, BK=32, G=32), "tl.atomic_add(o_ptr + on, acc)"),
    "transpose_through_a_reshape": (
        shapes._reshape,
        dict(x="*fp32", out="*fp32"),
        {},
        "tl.atomic_add(out + tl.arange(0, 64), result)",
    ),
    "permute_then_two_reductions": (
        shapes._chained,
        dict(x="*i32", out="*i32"),
        {},
        "tl.atomic_add(out + tl.arange(0, 16).reshape(4, 4), result)",
    ),
    "transpose_of_three_axes": (
        shapes._transpose3,
        dict(In="*fp32", Out="*fp32"),
        dict(PID_AXIS=0, INPUT_PID=False, OUTPUT_PID=False),
        "tl.atomic_add(Out + off_out + j[:, None, None] * 64 + i[None, :, None] * 16 + k[None, None, :], y)",
    ),
}


def _with_update(kernel, update):
    fn = triton.JITFunction(kernel.fn)
    stores = [line for line in fn.src.splitlines(True) if line.lstrip().startswith("tl.store(")]
    assert len(stores) == 1 and fn.src.count(stores[0]) == 1
    indent = stores[0][: len(stores[0]) - len(stores[0].lstrip())]
    fn._unsafe_update_src(fn.src.replace(stores[0], stores[0] + indent + update + "\n"))
    return fn


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_plain_kernel_lowers(name):
    kernel, signature, constants, _ = CASES[name]
    assert "kernel void" in _build_lowerer(kernel, signature, constants).lower()


@pytest.mark.parametrize("name", sorted(CASES))
def test_an_added_atomic_update_is_performed_or_refused(name):
    kernel, signature, constants, update = CASES[name]
    plain_lowerer = _build_lowerer(kernel, signature, constants)
    plain = plain_lowerer.lower()
    lowerer = _build_lowerer(_with_update(kernel, update), signature, constants)
    try:
        shader = lowerer.lower()
    except MetalNonRecoverableError:
        return
    # Lowered: no template stands in for the kernel, and the shader has an atomic the plain one lacks.
    assert getattr(lowerer, "_quant_matmul", None) is None
    assert shader.count("atomic") > plain.count("atomic"), "the atomic update is not in the shader"


# The same holds for an effect that is no operation of the kernel's own body: a helper that
# is not inlined stores through a call. Every one of the eleven kernels with this helper
# after its store lowered to the plain kernel's shader (found in review); the source's
# first output element is then -37 and the shader's is the product.
@triton.jit(noinline=True)
def _finish(out):
    tl.store(out, -37)


def _output(signature):
    return next(name for name in ("c_ptr", "o_ptr", "out", "Out") if name in signature)


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_store_made_by_a_called_helper_is_performed_or_refused(name):
    kernel, signature, constants, _ = CASES[name]
    kernel.fn.__globals__["_finish"] = _finish
    plain = _build_lowerer(kernel, signature, constants).lower()
    lowerer = _build_lowerer(_with_update(kernel, f"_finish({_output(signature)})"), signature, constants)
    try:
        shader = lowerer.lower()
    except MetalNonRecoverableError:
        return
    assert getattr(lowerer, "_quant_matmul", None) is None
    assert shader != plain and "-37" in shader and "_finish" in shader, "the helper's store is not in the shader"


requires_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires actual Metal")


@requires_mps
@pytest.mark.parametrize("name", ["int8_gemv", "int8_gemv_scale_in_the_reduce", "int4_gemv"])
def test_the_helper_s_store_reaches_the_output_or_the_launch_refuses(name):
    """One program on zero inputs: the product is zero everywhere, and the helper then stores
    -37 in the first element. The three vector products lower the helper; the launch may
    still refuse (today the lane-order proof does: the helper's one cell is also a cell of
    the product's store). A launch that runs has to leave -37 there."""
    kernel = CASES[name][0]
    kernel.fn.__globals__["_finish"] = _finish
    fn = _with_update(kernel, "_finish(o_ptr)")
    n = k = 32
    x = np.zeros(k, dtype=np.float32)
    if name == "int4_gemv":
        packed, scale, zero = np.zeros((n, k // 2), np.uint8), np.ones((n, 1), np.float32), np.zeros((n, 1), np.float32)
        launch = lambda f: quant._launch_gemv4(f, n, k, 32, 32, 32, x, packed, scale, zero, n)
    else:
        w, scale, zero = np.zeros((n, k), np.int8), np.ones(n, np.float32), np.zeros(n, np.float32)
        launch = lambda f: quant._launch_gemv8(f, n, k, 32, 32, x, w, scale, zero, n)
    assert launch(kernel).cpu().tolist() == [0.0] * n
    try:
        out = launch(fn)
    except MetalNonRecoverableError:
        return
    assert out.cpu().tolist() == [-37.0] + [0.0] * (n - 1)
