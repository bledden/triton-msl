"""An instance-level spy on a launch singleton does not outlive its test.

The second test depends on the first having run in the same session: together
they show that what ``monkeypatch.setattr(instance, ...)`` leaves behind is
removed, so a class-level guard in a later test is the method that gets called.
"""

import pytest
import torch

requires_mps = pytest.mark.skipif(
    not (torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")),
    reason="needs MPS + compile_shader",
)

pytest.importorskip("triton")  # the backend's driver module is imported through Triton's registry

_seen = []


@requires_mps
def test_a_test_spies_on_the_live_runtime_and_utils(monkeypatch):
    from triton_msl.backend.driver import _get_compile_shader_runtime, _get_utils

    runtime, utils = _get_compile_shader_runtime(), _get_utils()
    monkeypatch.setattr(runtime, "dispatch", runtime.dispatch)
    monkeypatch.setattr(utils, "launch", utils.launch)
    assert "dispatch" in vars(runtime) and "launch" in vars(utils)
    _seen.append(True)


@requires_mps
def test_the_next_test_finds_only_the_class_methods(monkeypatch):
    if not _seen:
        pytest.skip("needs the preceding test in the same session")
    from triton_msl.backend.compile_shader_runtime import CompileShaderRuntime
    from triton_msl.backend.driver import MetalUtils, _get_compile_shader_runtime, _get_utils

    runtime, utils = _get_compile_shader_runtime(), _get_utils()
    assert "dispatch" not in vars(runtime)
    assert "launch" not in vars(utils)

    def guard(self, *args, **kwargs):
        raise AssertionError("guard reached")

    monkeypatch.setattr(CompileShaderRuntime, "dispatch", guard)
    monkeypatch.setattr(MetalUtils, "launch", guard)
    with pytest.raises(AssertionError, match="guard reached"):
        runtime.dispatch(None, "k", [], threads=(1, 1, 1), group_size=(1, 1, 1))
    with pytest.raises(AssertionError, match="guard reached"):
        utils.launch()
