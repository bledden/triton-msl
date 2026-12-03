"""Launch boundaries of the optional single-tile native dot on Metal."""

import mmap
import os
import tempfile

import pytest
import torch
import triton  # noqa: F401

from tests.test_cpp_dense_dot_execution import _dense_dot


@pytest.fixture(autouse=True)
def optional_compiler():
    if os.environ.get("TRITON_MSL_USE_CPP") != "1":
        pytest.skip("requires the optional C++ compiler")
    pytest.importorskip("triton_msl._triton_msl_cpp")


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_rejected_dot_does_not_dispatch(monkeypatch, device):
    from triton_msl.backend.driver import MetalUtils
    from triton_msl.errors import MetalNonRecoverableError

    a = torch.ones(16, 16, device=device)
    b = torch.ones_like(a)
    c = torch.zeros_like(a)
    kernel = _dense_dot[(1,)](a, b, c, M=16, N=16, K=16)
    assert kernel.metadata.binary_route == "cpp"
    snapshot = [t.clone() for t in (a, b, c)]

    def unexpected_dispatch(*args, **kwargs):
        pytest.fail("a refused launch reached the Metal dispatcher")

    monkeypatch.setattr(MetalUtils, "launch", unexpected_dispatch)
    for grid, output, reason in [
        ((2,), c, "one program"),
        ((1,), c.flatten()[:-1], "covering its tile"),
        ((1,), a, "output overlaps|source.*order for the memory of argument\\(s\\) a, c"),
        ((1,), b, "output overlaps|source.*order for the memory of argument\\(s\\) b, c"),
    ]:
        with pytest.raises(MetalNonRecoverableError, match=reason):
            _dense_dot[grid](a, b, output, M=16, N=16, K=16)
        assert all(torch.equal(old, current) for old, current in zip(snapshot, (a, b, c)))


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_read_only_inputs_can_share_the_same_storage(device):
    a = torch.arange(256, dtype=torch.float32).remainder(11).reshape(16, 16).to(device)
    old = a.cpu().clone()
    c = torch.empty_like(a)
    kernel = _dense_dot[(1,)](a, a, c, M=16, N=16, K=16)
    assert kernel.metadata.binary_route == "cpp"
    assert torch.equal(c.cpu().double(), old.double() @ old.double())
    assert torch.equal(a.cpu(), old)


@pytest.mark.parametrize("shift", [0, 16])
def test_independent_host_mappings_of_overlapping_file_pages_preserve_dot(shift):
    # Separate mmap virtual addresses and StorageImpls covering the same file
    # page defeat virtual-range overlap detection. The dot must complete the
    # operand reads before updating any bytes in the output tile.
    with tempfile.TemporaryFile() as f:
        f.truncate(mmap.PAGESIZE)
        with mmap.mmap(f.fileno(), mmap.PAGESIZE) as amap, mmap.mmap(f.fileno(), mmap.PAGESIZE) as cmap:
            whole_a = torch.frombuffer(amap, dtype=torch.float32)
            whole_c = torch.frombuffer(cmap, dtype=torch.float32)
            assert whole_a.data_ptr() != whole_c.data_ptr()
            whole_a.fill_(-901)
            a = whole_a[16:272].view(16, 16)
            a.copy_(torch.arange(256).remainder(13).view(16, 16).float())
            c = whole_c[16 + shift : 272 + shift].view(16, 16)
            assert torch.equal(whole_a, whole_c)
            b = torch.arange(256).remainder(17).view(16, 16).float()
            old_b = b.clone()
            expected = whole_a.clone()
            expected[16 + shift : 272 + shift] = (a.double() @ b.double()).flatten().float()
            kernel = _dense_dot[(1,)](a, b, c, M=16, N=16, K=16)
            assert kernel.metadata.binary_route == "cpp"
            assert torch.equal(whole_c, expected)
            assert torch.equal(whole_a, expected)
            assert torch.equal(b, old_b)
            del a, c, whole_a, whole_c


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_inference_output_is_only_writable_in_inference_mode(monkeypatch, device):
    from triton_msl.backend.driver import MetalUtils
    from triton_msl.errors import MetalNonRecoverableError

    a = torch.eye(16, device=device)
    b = torch.arange(256, dtype=torch.float32).reshape(16, 16).to(device)
    with torch.inference_mode():
        c = torch.full_like(a, -741.0)
        assert _dense_dot[(1,)](a, b, c, M=16, N=16, K=16).metadata.binary_route == "cpp"
        assert torch.equal(c, b)

    def unexpected_dispatch(*args, **kwargs):
        pytest.fail("an unwritable inference output reached the Metal dispatcher")

    monkeypatch.setattr(MetalUtils, "launch", unexpected_dispatch)
    with pytest.raises(MetalNonRecoverableError, match="inference output"):
        _dense_dot[(1,)](a, b, c, M=16, N=16, K=16)
    assert torch.equal(c, b)
