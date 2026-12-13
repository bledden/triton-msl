"""A one-element tile must not multiply an in-place call by the default group width."""

import pytest
import triton
import triton.language as tl
from triton._C.libtriton import ir
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from triton_msl.backend.compiler import MetalBackend
from triton_msl.codegen.msl_emitter import emit_msl


@triton.jit(noinline=True)
def _bump(C, k):
    tl.store(C + k, tl.load(C + k) + 1.0)


@triton.jit
def _copy_and_bump(X, Y, C, BLOCK: tl.constexpr):
    k = tl.program_id(0)
    i = k * BLOCK + tl.arange(0, BLOCK)
    tl.store(Y + i, tl.load(X + i) * 2.0)
    _bump(C, k)


@triton.jit
def _nested_copy(X, Y, C, BLOCK: tl.constexpr):
    k = tl.program_id(0)
    if k > 0:
        i = k * BLOCK + tl.arange(0, BLOCK)
        tl.store(Y + i, tl.load(X + i))
    tl.store(C + k, 1.0)


@pytest.mark.parametrize("kernel", [_copy_and_bump, _nested_copy], ids=["helper", "nested"])
@pytest.mark.parametrize("width", [1, 2, 64])
def test_generic_group_covers_the_tile_once(kernel, width):
    # Inspect the dispatch before launch. Even a duplicate increment can
    # look right if all threads happen to load before any of them stores.
    target = GPUTarget("metal", "apple-m4", 32)
    backend = MetalBackend(target)
    opts = backend.parse_options({})
    context = ir.context()
    ir.load_dialects(context)
    source = ASTSource(kernel, dict.fromkeys(("X", "Y", "C"), "*fp32"), constexprs={"BLOCK": width})
    mod = source.make_ir(target, opts, backend.get_codegen_implementation(opts), backend.get_module_map(), context)
    meta = {}
    mod = backend.make_ttir(mod, meta, opts)
    mod = backend.make_ttgir(mod, meta, opts)
    shader = emit_msl(mod, meta, opts)
    if kernel is _copy_and_bump:
        assert "tt.call" in str(mod)
        assert "_bump" in shader.split("kernel void", 1)[1].split("{", 1)[1]
    assert meta["access_plan"]["block"] == width
    assert meta["block_size"] == width
    assert meta["access_plan"]["threads"] == [width, False]
