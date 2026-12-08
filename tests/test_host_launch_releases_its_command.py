"""A finished host launch leaves no Metal command object behind.

``-[MTLCommandQueue commandBuffer]`` and ``computeCommandEncoder`` return
autoreleased objects. A Python thread has no autorelease pool that drains, so
without one around the launch every host launch kept its command buffer and
encoder for the life of the process (about 1.9 KB of footprint per launch).
The witness is a weak reference to the real command buffer: it must be empty
once the launch has returned and Python holds no proxy.
"""

import gc
from types import SimpleNamespace

import objc
import pytest
import torch
import triton
import triton.language as tl

from triton_msl.backend import driver
from triton_msl.buffer_pool import PAGE_SIZE


@triton.jit
def add(X, Y, O, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(O + i, tl.load(X + i, i < N, 0) + tl.load(Y + i, i < N, 0), i < N)


@pytest.mark.parametrize("n", [1 << 16, 1000], ids=["wrapped operands", "pooled copies"])
def test_a_finished_host_launch_does_not_keep_its_command_buffer(monkeypatch, n):
    assert torch.backends.mps.is_available(), "runner must provide real Metal"
    generator = torch.Generator().manual_seed(3)
    x, y, out = torch.randn(n, generator=generator), torch.randn(n, generator=generator), torch.zeros(n)
    if n == 1 << 16:
        assert all(t.data_ptr() % PAGE_SIZE == 0 for t in (x, y, out))
    call = lambda: add[((n + 1023) // 1024,)](x, y, out, n, BLOCK=1024)  # noqa: E731
    call()
    assert torch.equal(out, x + y)
    utils = driver._get_utils()
    queue = utils.command_queue
    commands = []

    def create():
        command = queue.commandBuffer()
        commands.append(objc.WeakRef(command))
        return command

    monkeypatch.setattr(utils, "_command_queue", SimpleNamespace(commandBuffer=create))
    launches = 6
    for _ in range(launches):
        out.zero_()
        call()
        assert torch.equal(out, x + y)
    gc.collect()
    assert len(commands) == launches, "this call must take the host launch"
    alive = sum(reference() is not None for reference in commands)
    assert alive == 0, f"{alive} of {launches} command buffers outlived their launch"
