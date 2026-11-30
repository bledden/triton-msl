"""The fused matmul templates (row softmax, pointwise epilogue) replace the whole program.

They emit the staged dot, the epilogue and one store. An atomic or a device print written beside
that computation was not emitted: the shader of a matmul + softmax with ``tl.atomic_add(P, 1)``
was byte-identical to the one without it, with P bound and never touched. A program with an
operation the template does not replay and that is not known to be pure is now refused.
Device-free: nothing is launched.
"""

import pytest
import triton
import triton.language as tl
from triton._C.libtriton import ir
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from triton_msl.backend.compiler import MetalBackend
from triton_msl.codegen.msl_emitter import emit_msl
from triton_msl.errors import MetalNonRecoverableError


@triton.jit
def _softmax(A, B, C, P, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, EFF: tl.constexpr):
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = tl.load(A + rm[:, None] * K + rk[None, :], volatile=EFF == 7)
    b = tl.load(B + rk[:, None] * N + rn[None, :])
    x = tl.dot(a, b)
    x = x - tl.max(x, axis=1)[:, None]
    e = tl.exp(x)
    y = e / tl.sum(e, axis=1)[:, None]
    tl.store(C + rm[:, None] * N + rn[None, :], y)
    if EFF == 1:
        tl.atomic_add(P, 1)
    if EFF == 2:
        tl.device_print("m", M)
    if EFF == 3:
        tl.atomic_max(P + rm, tl.max(y, axis=1).to(tl.int32))
    if EFF == 4:
        tl.atomic_cas(P, 0, 1)
    if EFF == 5:
        tl.debug_barrier()
    if EFF == 6:
        tl.load(P, volatile=True)


@triton.jit
def _epilogue(A, B, C, P, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, EFF: tl.constexpr):
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = tl.load(A + rm[:, None] * K + rk[None, :], volatile=EFF == 7)
    b = tl.load(B + rk[:, None] * N + rn[None, :])
    x = tl.dot(a, b)
    x = tl.maximum(x, 0.0)
    tl.store(C + rm[:, None] * N + rn[None, :], x)
    if EFF == 1:
        tl.atomic_add(P, 1)
    if EFF == 2:
        tl.device_print("m", M)
    if EFF == 3:
        tl.atomic_max(P + rm, tl.max(x, axis=1).to(tl.int32))
    if EFF == 4:
        tl.atomic_cas(P, 0, 1)
    if EFF == 5:
        tl.debug_barrier()
    if EFF == 6:
        tl.load(P, volatile=True)


SIGNATURE = {"A": "*fp32", "B": "*fp32", "C": "*fp32", "P": "*i32", "M": "i32", "N": "i32", "K": "i32"}
KERNELS = {"softmax": _softmax, "epilogue": _epilogue}
EFFECTS = {1: "atomic add", 2: "device print", 3: "tensor atomic max", 4: "atomic cas"}


def _shader(kernel, effect):
    constants = {"BM": 32, "BN": 32, "BK": 32, "EFF": effect}
    signature = {name: ("constexpr" if name in constants else SIGNATURE[name]) for name in kernel.arg_names}
    backend = MetalBackend(GPUTarget("metal", "apple-m4", 32))
    options = backend.parse_options({"num_warps": 4})
    context = ir.context()
    ir.load_dialects(context)
    module = ASTSource(kernel, signature, constants).make_ir(
        backend.target, options, backend.get_codegen_implementation(options), backend.get_module_map(), context
    )
    module = backend.make_ttgir(backend.make_ttir(module, {}, options), {}, options)
    return emit_msl(module, {}, options)


@pytest.mark.parametrize("name", KERNELS)
def test_the_plain_program_still_takes_the_fused_template(name):
    text = _shader(KERNELS[name], 0)
    assert "_mmarg" in text


@pytest.mark.parametrize("name", KERNELS)
@pytest.mark.parametrize("effect", EFFECTS, ids=EFFECTS.values())
def test_an_effect_beside_the_fused_computation_is_kept_or_refused(name, effect):
    plain = _shader(KERNELS[name], 0)
    try:
        text = _shader(KERNELS[name], effect)
    except MetalNonRecoverableError:
        return
    assert text != plain, "the shader is the plain program's: the effect was dropped"
    if effect != 2:
        assert "atomic" in text


@pytest.mark.parametrize("name", KERNELS)
def test_the_refusal_names_the_operation(name):
    with pytest.raises(MetalNonRecoverableError, match="tt.atomic_rmw"):
        _shader(KERNELS[name], 1)


@pytest.mark.parametrize("name", KERNELS)
@pytest.mark.parametrize("effect", [6, 7], ids=["unused-volatile-read", "volatile-dot-operand"])
def test_the_template_preserves_the_source_volatile_load_contract_by_refusing(name, effect):
    with pytest.raises(MetalNonRecoverableError, match=r"volatile.*tt\.load"):
        _shader(KERNELS[name], effect)
