"""Device-free checks of the runtime contract for the native single-tile dot."""

from types import SimpleNamespace

import pytest
import torch
import triton  # noqa: F401

from triton_msl.backend.driver import _check_cpp_dense_dot, _cpp_dot_buffers
from triton_msl.errors import MetalNonRecoverableError


def check(args, *, grid=(1, 1, 1), limit=1024):
    record = ("cpp_dense_dot_v1", 16, 32, 16, "a" * 64, None)
    pipeline = SimpleNamespace(maxTotalThreadsPerThreadgroup=lambda: limit)
    return _check_cpp_dense_dot(record, args, grid, 512, pipeline)


def arguments():
    return [torch.zeros(i) for i in (256, 512, 512)]


def test_input_sharing_and_disjoint_output_views():
    backing = torch.empty(1024)
    check([backing[:256], backing[:512], backing[512:]])


@pytest.mark.parametrize("index", [0, 1, 2])
def test_short_buffer_is_refused(index):
    args = arguments()
    args[index] = args[index][1:]
    with pytest.raises(MetalNonRecoverableError, match="covering its tile"):
        check(args)


@pytest.mark.parametrize("index", [0, 1])
def test_overlapping_output_is_refused(index):
    args = arguments()
    args[index] = args[2]
    with pytest.raises(MetalNonRecoverableError, match="overlaps"):
        check(args)


def test_geometry_refused_before_dispatch():
    with pytest.raises(MetalNonRecoverableError, match="one program"):
        check(arguments(), grid=(1, 2, 1))
    with pytest.raises(MetalNonRecoverableError, match="thread limit"):
        check(arguments(), limit=256)


def test_staging_preserves_other_cells_and_owns_only_the_tiles():
    backing = torch.arange(32768, dtype=torch.float32)
    a = backing[7:263]
    b = backing[1024:4096]
    c = backing[5000:]
    check([a, b, c])
    staged, output = _cpp_dot_buffers([a, b, c], 16, 32, 16)
    assert [t.untyped_storage().nbytes() for t in staged] == [1024, 2048, 2048]
    assert torch.equal(staged[2], c[:512])
    a_copy = a.clone()
    a.zero_()
    assert torch.equal(staged[0], a_copy)
    before = backing.clone()
    backing[-1] = -2
    staged[2].fill_(88)
    output.copy_(staged[2])
    before[5000:5512] = 88
    before[-1] = -2
    assert torch.equal(backing, before)


def test_inference_output_can_only_be_written_inside_inference_mode():
    a, b, _ = arguments()
    with torch.inference_mode():
        out = torch.zeros(512)
        check([a, b, out])
    with pytest.raises(MetalNonRecoverableError, match="inference mode"):
        check([a, b, out])
