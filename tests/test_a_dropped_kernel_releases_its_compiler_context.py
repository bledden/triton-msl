"""A kernel that has been compiled and dropped gives back Triton's compiler context.

Triton attaches the MLIR context to its module object (``module.context = context``)
so the context lives as long as the module. Both are pybind11 objects. When
PyTorch is imported before Triton's binary and the two share one pybind11
internals version, the shared base type's deallocator comes from PyTorch's
pybind11, which does not release a module's attributes on Python 3.12+ (they live
in a managed dictionary it never clears). The context then outlives every
compile: about 690 KB of process memory per distinct kernel, measured on
Python 3.14 with PyTorch 2.12.1.

The witness is a weak reference to each context Triton creates. Whether the
unfixed backend fails here depends on the installed Triton and PyTorch builds;
nothing in the test reads a version.
"""

import gc
import linecache
import types
import uuid
import weakref

import torch
import triton
import triton.language as tl
from triton._C.libtriton import ir

from triton_msl.backend import compiler


# Triton creates a context only when it compiles. A constant no earlier run used
# keeps these kernels out of any compile cache left on disk.
_THIS_RUN = uuid.uuid4().int % 10**9


def compile_and_drop(index, x, out):
    source = (
        "def body(X, O, N, BLOCK: tl.constexpr):\n"
        "    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)\n"
        f"    tl.store(O + offs, tl.load(X + offs, offs < N, 0) * {index}.75 + {_THIS_RUN}.0, offs < N)\n"
    )
    name = f"<dropped-context-kernel-{index}>"
    linecache.cache[name] = (len(source), None, source.splitlines(True), name)
    try:
        scope = {"tl": tl}
        exec(compile(source, name, "exec"), scope)
        triton.jit(scope["body"]).warmup(x, out, x.numel(), BLOCK=1024, grid=(1,))
    finally:
        del linecache.cache[name]


def test_compiled_and_dropped_kernels_release_their_compiler_context(monkeypatch):
    contexts = []
    create = ir.context

    def watching(*args, **kwargs):
        context = create(*args, **kwargs)
        contexts.append(weakref.ref(context))
        return context

    monkeypatch.setattr(ir, "context", watching)
    x, out = torch.arange(1000, dtype=torch.float32), torch.zeros(1000)
    kernels = 5
    for index in range(kernels):
        compile_and_drop(9300 + index, x, out)
    gc.collect()
    assert len(contexts) == kernels
    alive = sum(reference() is not None for reference in contexts)
    assert alive == 0, f"{alive} of {kernels} compiler contexts outlived their dropped kernels"


class _Module:
    """Stands in for Triton's module object: weakly referenceable, with attributes."""


def test_module_attributes_are_released_only_after_the_module_is_gone():
    module, context = _Module(), _Module()
    module.context = context
    alive = weakref.ref(context)
    compiler._release_attributes_with_module(module)
    compiler._release_attributes_with_module(module)  # Every stage may ask; one release is registered.
    del context
    gc.collect()
    assert alive() is module.context, "the context must stay while its module is alive"
    held = vars(module)  # What an unfixed deallocator leaves behind.
    del module
    gc.collect()
    assert alive() is None and held == {}


def test_a_live_module_keeps_its_context_at_interpreter_exit():
    module = _Module()
    module.context = _Module()
    compiler._release_attributes_with_module(module)
    (release,) = [f for f in weakref.finalize._registry if f.peek() is not None and f.peek()[0] is module]
    assert release.atexit is False, "emptying a live module's attributes at exit would free its context first"


def test_an_object_without_attributes_is_left_alone():
    compiler._release_attributes_with_module("not a module")
    compiler._release_attributes_with_module(None)


class _NoWeakReferences:
    __slots__ = ("__dict__",)


def test_an_object_without_weak_references_is_left_alone_and_unmarked():
    module = _NoWeakReferences()
    module.context = object()
    compiler._release_attributes_with_module(module)
    assert list(vars(module)) == ["context"]


def test_an_object_whose_attributes_are_not_a_plain_dictionary_is_left_alone():
    registered = len(weakref.finalize._registry)
    compiler._release_attributes_with_module(_Module)  # A class: its attributes are a read-only view.
    assert type(vars(_Module)) is types.MappingProxyType and len(weakref.finalize._registry) == registered


def test_every_stage_that_is_handed_a_module_registers_the_release(monkeypatch):
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import Language

    for use_cpp in (False, True):
        if use_cpp:
            monkeypatch.setenv("TRITON_MSL_USE_CPP", "1")
        else:
            monkeypatch.delenv("TRITON_MSL_USE_CPP", raising=False)
        seen = []
        monkeypatch.setattr(compiler, "_release_attributes_with_module", seen.append)
        for name in ("make_ttir", "make_ttgir", "make_msl"):
            monkeypatch.setattr(
                compiler.MetalBackend, name, staticmethod(lambda src, metadata, options: src), raising=True
            )
        monkeypatch.setattr(compiler.MetalBackend, "_cpp_load_failure", lambda self: None)
        backend = compiler.MetalBackend(GPUTarget("metal", "apple-m", 64))
        stages = {}
        backend.add_stages(stages, backend.parse_options({}), Language.TRITON)
        for name in ("ttir", "ttgir", "msl"):
            module, metadata = _Module(), {}
            stages[name](module, metadata)
            assert seen[-1] is module, f"the {name} stage did not register the release (C++ route: {use_cpp})"
        assert ("cpp_ttgir" in metadata) is use_cpp, "the C++ route's own msl stage must be the one exercised"


_TTGIR = """module attributes {"ttg.num-ctas" = 1 : i32,
  "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @NAME(%out: !tt.ptr<f32>) {
    %c = arith.constant 1.0 : f32
    tt.store %out, %c : !tt.ptr<f32>
    tt.return
  }
}"""


def test_a_compile_from_a_ttgir_file_on_the_cpp_route_releases_its_context(tmp_path, monkeypatch):
    """A ``.ttgir`` input starts at the msl stage, which the C++ route replaces with its own."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import IRSource, Language

    monkeypatch.setenv("TRITON_MSL_USE_CPP", "1")
    monkeypatch.delenv("TRITON_MSL_FORCE_PYTHON", raising=False)
    monkeypatch.setattr(compiler.MetalBackend, "_cpp_load_failure", lambda self: None)
    backend = compiler.MetalBackend(GPUTarget("metal", "apple-m4", 32))
    options = backend.parse_options({})
    stages = {}
    backend.add_stages(stages, options, Language.TRITON)
    contexts = []
    kernels = 5
    for index in range(kernels):
        path = tmp_path / f"kernel_{index}.ttgir"
        path.write_text(_TTGIR.replace("NAME", f"from_ttgir_{index}"))
        context = ir.context()
        ir.load_dialects(context)
        source = IRSource(str(path), context, backend)
        contexts.append(weakref.ref(context))
        # As Triton's compile does for an IR file: the module takes the context, then the msl stage runs.
        module = source.make_ir(backend.target, options, None, None, context)
        assert module.context is context
        metadata = {}
        msl = stages["msl"](module, metadata)
        assert f"kernel void from_ttgir_{index}(" in msl and "cpp_ttgir" in metadata
        del source, module, context
    gc.collect()
    alive = sum(reference() is not None for reference in contexts)
    assert alive == 0, f"{alive} of {kernels} compiler contexts outlived their dropped modules"
