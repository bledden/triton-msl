"""A kernel that is dropped gives its Metal library and pipeline state back.

PyObjC before 13.0 over-retains what ``newLibraryWithURL:error:``,
``newFunctionWithName:`` and ``newComputePipelineStateWithFunction:error:``
return (ronaldoussoren/pyobjc#690), so a compiled kernel's Metal objects stayed
for the life of the process after Triton unloaded it: about 20 KB per kernel.
The witness is a weak reference to each real object, taken when the backend
loads it. Nothing here reads the PyObjC version.
"""

import gc
import linecache

import Foundation
import objc
import pytest
import torch
import triton
import triton.language as tl
from triton.runtime.driver import driver as active_driver

from triton_msl import _metal_owned


@pytest.fixture
def utils():
    assert torch.backends.mps.is_available(), "runner must provide real Metal"
    return active_driver.active.utils


def compile_launch_and_drop(index, x, out):
    source = (
        "def body(X, O, N, BLOCK: tl.constexpr):\n"
        "    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)\n"
        f"    tl.store(O + offs, tl.load(X + offs, offs < N, 0) * {index}.25 + 3.0, offs < N)\n"
    )
    name = f"<dropped-kernel-{index}>"
    linecache.cache[name] = (len(source), None, source.splitlines(True), name)
    try:
        scope = {"tl": tl}
        exec(compile(source, name, "exec"), scope)
        kernel = triton.jit(scope["body"])
        kernel[(1,)](x, out, x.numel(), BLOCK=1024)
        assert torch.equal(out, x * (index + 0.25) + 3.0)
    finally:
        del linecache.cache[name]


def test_dropped_kernels_release_their_library_and_pipeline(utils, monkeypatch):
    libraries, pipelines = [], []
    load = type(utils).load_binary

    def watching(self, *args, **kwargs):
        loaded = load(self, *args, **kwargs)
        libraries.append(objc.WeakRef(loaded[0]))
        pipelines.append(objc.WeakRef(loaded[1]))
        return loaded

    monkeypatch.setattr(type(utils), "load_binary", watching)
    x, out = torch.arange(1000, dtype=torch.float32), torch.zeros(1000)
    kernels = 5
    for index in range(kernels + 1):
        compile_launch_and_drop(9100 + index, x, out)
    gc.collect()
    assert len(pipelines) == kernels + 1
    # The most recently launched kernel can still be referenced (it is on every
    # PyObjC version, fixed bridge included); every earlier one must be gone.
    alive = (sum(r() is not None for r in libraries[:-1]), sum(r() is not None for r in pipelines[:-1]))
    assert alive == (0, 0), f"{alive[0]} libraries and {alive[1]} pipeline states outlived {kernels} dropped kernels"


def test_a_new_command_queue_has_one_owner(utils):
    queue = _metal_owned.command_queue(utils.device)
    assert int(queue.retainCount()) == 1
    assert queue.commandBuffer() is not None


def test_a_missing_library_reports_its_error_and_no_object(utils, tmp_path):
    url = Foundation.NSURL.fileURLWithPath_(str(tmp_path / "absent.metallib"))
    library, error = _metal_owned.library_with_url(utils.device, url)
    assert library is None
    assert error is not None and str(error.localizedDescription())


def test_a_loaded_kernel_resolves_only_the_functions_it_has(utils, monkeypatch):
    seen = []
    load = type(utils).load_binary

    def watching(self, *args, **kwargs):
        loaded = load(self, *args, **kwargs)
        seen.append((loaded[0], args[0]))
        return loaded

    monkeypatch.setattr(type(utils), "load_binary", watching)
    x, out = torch.arange(1000, dtype=torch.float32), torch.zeros(1000)
    compile_launch_and_drop(9200, x, out)
    library, name = seen[0]
    assert int(library.retainCount()) == 1
    function = _metal_owned.function_with_name(library, name)
    assert function is not None and str(function.name()) == name
    assert _metal_owned.function_with_name(library, name + "_absent") is None
    pipeline, error = _metal_owned.compute_pipeline_state(utils.device, function)
    assert error is None and int(pipeline.retainCount()) == 1
