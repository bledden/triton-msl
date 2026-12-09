"""Copying an operand into or out of a Metal buffer leaves no Python object behind.

A host launch reads a buffer's bytes once per copied operand, per scalar and per
copy-back. PyObjC before 13.0 leaks one small object from every
``buffer.contents().as_buffer(n)`` (two on 12.2.2), so a launch on small CPU
tensors left five behind: about 170 bytes per launch for the life of the
process. The backend now reads the ``contents`` pointer itself.

The witness is the interpreter's count of live allocated blocks. Nothing here
reads the PyObjC version.
"""

import ctypes
import gc
import struct
import sys
from types import SimpleNamespace

import Metal
import pytest
import torch
import triton
import triton.language as tl

from triton_msl import _metal_owned


def live_blocks():
    gc.collect()
    return sys.getallocatedblocks()


@pytest.fixture(scope="module")
def device():
    assert torch.backends.mps.is_available(), "runner must provide real Metal"
    return Metal.MTLCreateSystemDefaultDevice()


@triton.jit
def _add(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask) + tl.load(y_ptr + offs, mask=mask), mask=mask)


def test_a_host_launch_on_copied_tensors_leaves_no_python_objects():
    n = 1000  # 4,000 bytes: not page-aligned storage, so each operand is copied through a pooled buffer.
    x, y, out = torch.randn(n), torch.randn(n), torch.zeros(n)
    for _ in range(300):
        _add[(1,)](x, y, out, n, BLOCK=1024)
    before = live_blocks()
    launches = 2000
    for _ in range(launches):
        _add[(1,)](x, y, out, n, BLOCK=1024)
    left = (live_blocks() - before) / launches
    assert torch.equal(out, x + y)
    assert left < 0.25, f"{left:.2f} Python objects left behind per host launch"


def test_the_view_is_the_buffer_memory_and_is_writable(device):
    buffer = _metal_owned.with_length(device, 64, Metal.MTLResourceStorageModeShared)
    view = _metal_owned.contents(buffer, 64)
    assert len(view) == 64 and not view.readonly
    view[:4] = b"\x01\x02\x03\x04"
    struct.pack_into("Q", view, 8, 0x1122334455667788)
    ctypes.memmove((ctypes.c_char * 4).from_buffer(view, 16), b"abcd", 4)
    seen = bytes(buffer.contents().as_buffer(64))
    assert (
        seen[:4] == b"\x01\x02\x03\x04"
        and seen[8:16] == struct.pack("Q", 0x1122334455667788)
        and seen[16:20] == b"abcd"
    )
    assert int.from_bytes(_metal_owned.contents(buffer, 4), "little") == 0x04030201
    assert len(_metal_owned.contents(buffer, 16)) == 16


def test_reading_the_view_leaves_no_python_objects(device):
    buffer = _metal_owned.with_length(device, 4096, Metal.MTLResourceStorageModeShared)
    for _ in range(200):
        _metal_owned.contents(buffer, 4096)
    before = live_blocks()
    for _ in range(5000):
        _metal_owned.contents(buffer, 4096)
    assert (live_blocks() - before) / 5000 < 0.01


def test_a_view_longer_than_the_buffer_is_refused(device):
    buffer = _metal_owned.with_length(device, 64, Metal.MTLResourceStorageModeShared)
    with pytest.raises(ValueError, match="65 bytes of a 64-byte"):
        _metal_owned.contents(buffer, 65)


def test_a_view_of_no_bytes_is_empty_and_writable(device):
    buffer = _metal_owned.with_length(device, 64, Metal.MTLResourceStorageModeShared)
    view = _metal_owned.contents(buffer, 0)
    assert len(view) == 0 and not view.readonly and int.from_bytes(view, "little") == 0


def test_a_substitute_buffer_is_read_through_its_own_methods():
    backing = bytearray(8)
    substitute = SimpleNamespace(contents=lambda: SimpleNamespace(as_buffer=lambda n: memoryview(backing)[:n]))
    view = _metal_owned.contents(substitute, 4)
    view[:4] = b"wxyz"
    assert bytes(backing[:4]) == b"wxyz"
