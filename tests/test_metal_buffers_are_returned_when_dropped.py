"""A Metal buffer the backend creates is returned to the device when Python drops it.

PyObjC before 13.0 treats ``-[MTLDevice newBuffer...]`` as returning a borrowed
reference and retains it again, so the proxy's release never frees the buffer
(ronaldoussoren/pyobjc#690). A host launch on page-aligned CPU tensors wraps
each operand on every call; with that extra reference the device's allocation
count grew by the wrapped bytes per launch until PyTorch could not allocate.

The references here are the device's own allocation count and the object's
retain count, on real Metal. Nothing in this file reads the PyObjC version: the
same assertions hold where the bridge is fixed and where it is not.
"""

import ctypes
import gc
import mmap

import pytest
import torch
import triton
import triton.language as tl

from triton_msl.backend import driver
from triton_msl.buffer_pool import MetalBufferPool, PAGE_SIZE

MIB = 1 << 20
COUNT = 48


@pytest.fixture
def utils():
    assert torch.backends.mps.is_available(), "runner must provide real Metal"
    return driver._get_utils()


def allocated(device):
    gc.collect()
    return int(device.currentAllocatedSize())


def backing(nbytes):
    memory = mmap.mmap(-1, nbytes)
    return memory, ctypes.addressof(ctypes.c_char.from_buffer(memory))


def makers(utils):
    memory, address = backing(MIB)
    pool = MetalBufferPool(utils.device)
    pool._max_per_class = 0  # every release evicts
    pool._max_scalars = 0

    def pooled():
        buffer, mapping, size = pool.acquire(MIB)
        pool.release(buffer, mapping, size)
        return buffer

    def scalar():
        buffer = pool.acquire_scalar(MIB)
        pool.release_scalar(buffer, MIB)
        return buffer

    return memory, {
        "wrap caller memory": lambda: utils.make_buffer_from_ptr(address, MIB),
        "allocate": lambda: utils.make_buffer(MIB),
        "allocate with data": lambda: utils.make_buffer_with_data(bytes(MIB), MIB),
        "pool buffer after eviction": pooled,
        "scalar buffer past the pool limit": scalar,
    }


KINDS = [
    "wrap caller memory",
    "allocate",
    "allocate with data",
    "pool buffer after eviction",
    "scalar buffer past the pool limit",
]


@pytest.mark.parametrize("kind", KINDS)
def test_the_proxy_is_the_only_owner(utils, kind):
    memory, make = makers(utils)
    buffer = make[kind]()
    assert int(buffer.length()) == MIB
    assert int(buffer.retainCount()) == 1
    del buffer, make
    gc.collect()
    memory.close()


@pytest.mark.parametrize("kind", KINDS)
def test_dropped_buffers_leave_the_device_allocation_count(utils, kind):
    memory, make = makers(utils)
    make[kind]()  # first use may create one-time device state
    before = allocated(utils.device)
    for _ in range(COUNT):
        make[kind]()
    growth = allocated(utils.device) - before
    assert growth < 4 * MIB, f"{growth / MIB:.1f} MiB still counted after dropping {COUNT} one-MiB buffers"
    del make
    gc.collect()
    memory.close()


def test_a_held_buffer_stays_counted_and_usable_until_dropped(utils):
    """The fix must not free early: the count falls only when the last reference goes."""
    before = allocated(utils.device)
    held = [utils.make_buffer(MIB) for _ in range(8)]
    assert allocated(utils.device) - before >= 8 * MIB
    for index, buffer in enumerate(held):
        view = buffer.contents().as_buffer(MIB)
        view[0:4] = index.to_bytes(4, "little")
        del view
    assert [int.from_bytes(bytes(b.contents().as_buffer(MIB)[0:4]), "little") for b in held] == list(range(8))
    del held, buffer
    assert allocated(utils.device) - before < MIB


def test_a_wrapped_buffer_reads_and_writes_the_callers_memory(utils):
    memory, address = backing(4 * PAGE_SIZE)
    buffer = utils.make_buffer_from_ptr(address, 4 * PAGE_SIZE)
    memory[100:104] = b"host"
    view = buffer.contents().as_buffer(4 * PAGE_SIZE)
    assert bytes(view[100:104]) == b"host"
    view[200:204] = b"gpu!"
    del view
    assert memory[200:204] == b"gpu!"
    del buffer
    gc.collect()
    assert memory[200:204] == b"gpu!"  # dropping the wrapper leaves the caller's memory alone
    memory.close()


@triton.jit
def add(X, Y, O, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(O + i, tl.load(X + i, i < N, 0) + tl.load(Y + i, i < N, 0), i < N)


def operands(layout, n):
    generator = torch.Generator().manual_seed(11)
    xc, yc = torch.randn(n, generator=generator), torch.randn(n, generator=generator)
    if layout == "aligned":
        x, y, out = xc.clone(), yc.clone(), torch.full((n,), -7.0)
        assert all(t.data_ptr() % PAGE_SIZE == 0 for t in (x, y, out))
        return x, y, out, xc + yc, (xc, yc)
    # each operand is a view at an offset inside its own four-times-larger storage
    bx, by, bo = torch.zeros(4 * n), torch.zeros(4 * n), torch.full((4 * n,), -7.0)
    bx[n + 5 : 2 * n + 5] = xc
    by[2 * n + 3 : 3 * n + 3] = yc
    return bx[n + 5 : 2 * n + 5], by[2 * n + 3 : 3 * n + 3], bo[n + 1 : 2 * n + 1], xc + yc, (xc, yc)


@pytest.mark.parametrize("layout", ["aligned", "offset views"])
def test_repeated_cpu_tensor_launches_do_not_accumulate_device_allocation(utils, layout):
    n = 1 << 18  # one MiB of fp32 per operand
    x, y, out, want, (x_before, y_before) = operands(layout, n)
    wrapped = []
    wrap = utils.make_buffer_from_ptr

    def counting(pointer, nbytes):
        wrapped.append(nbytes)
        return wrap(pointer, nbytes)

    call = lambda: add[(n // 1024,)](x, y, out, n, BLOCK=1024)  # noqa: E731
    call()
    assert torch.equal(out, want)
    utils.make_buffer_from_ptr = counting
    try:
        call()
    finally:
        del utils.make_buffer_from_ptr
    assert len(wrapped) == 3, "this layout must take the wrap-in-place host route"
    per_launch = sum(wrapped)
    before = allocated(utils.device)
    launches = 200
    for _ in range(launches):
        out.fill_(-7.0)
        call()
    growth = allocated(utils.device) - before
    assert torch.equal(out, want)
    assert torch.equal(x, x_before) and torch.equal(y, y_before)
    assert growth < per_launch, (
        f"{growth / MIB:.1f} MiB still counted after {launches} launches wrapping {per_launch / MIB:.0f} MiB each"
    )
    zeros = torch.zeros(16 * MIB // 4, device="mps")  # PyTorch can still allocate on the device
    zeros += 1.0
    assert float(zeros[-1].item()) == 1.0


def test_a_wrapper_dropped_before_the_command_finishes_still_delivers_the_result(utils):
    """Metal's own contract, which the fix leans on: a command buffer keeps what it binds.

    This builds its command the way ``MetalUtils.launch`` does (``commandBuffer``, retained
    references); ``tests/test_host_launch_releases_its_command.py`` and the host lifetime tests
    hand the product a queue that offers only that constructor.
    """
    import Metal

    n = 1 << 18
    x, y, out, want, _ = operands("aligned", n)
    add[(n // 1024,)](x, y, out, n, BLOCK=1024)
    captured = []
    launch = utils.launch

    def capture(pipeline, grid, threads, buffers, sync=True):
        captured.append((pipeline, grid, threads, [offset for _, offset in buffers], len(buffers)))
        return launch(pipeline, grid, threads, buffers, sync=sync)

    utils.launch = capture
    try:
        add[(n // 1024,)](x, y, out, n, BLOCK=1024)
    finally:
        del utils.launch
    pipeline, grid, threads, offsets, count = captured[0]
    assert count >= 3 and offsets[:3] == [0, 0, 0]
    scalars = []
    for _ in range(25):
        out.fill_(-7.0)
        command = utils.command_queue.commandBuffer()
        encoder = command.computeCommandEncoder()
        encoder.setComputePipelineState_(pipeline)
        tensors = [utils.make_buffer_from_ptr(t.data_ptr(), t.numel() * 4) for t in (x, y, out)]
        if not scalars:
            # the remaining bindings are the launch's scalar payload; rebuild it from a real launch
            real = []

            def keep(pipeline_, grid_, threads_, buffers, sync=True):
                real.extend(buffers)
                return launch(pipeline_, grid_, threads_, buffers, sync=sync)

            utils.launch = keep
            try:
                add[(n // 1024,)](x, y, out, n, BLOCK=1024)
            finally:
                del utils.launch
            for buffer, offset in real[3:]:
                size = int(buffer.length())
                copy = utils.make_buffer_with_data(bytes(buffer.contents().as_buffer(size)), size)
                scalars.append((copy, offset))
            out.fill_(-7.0)
        for index, buffer in enumerate(tensors):
            encoder.setBuffer_offset_atIndex_(buffer, 0, index)
        for index, (buffer, offset) in enumerate(scalars, start=3):
            encoder.setBuffer_offset_atIndex_(buffer, offset, index)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(Metal.MTLSizeMake(*grid), Metal.MTLSizeMake(*threads))
        encoder.endEncoding()
        del tensors, buffer, encoder  # the wrappers' only Python references
        gc.collect()
        command.commit()
        command.waitUntilCompleted()
        assert command.status() == Metal.MTLCommandBufferStatusCompleted
        assert torch.equal(out, want)


def test_wrapping_more_bytes_than_the_view_holds_is_refused(utils):
    from triton_msl import _metal_owned as _metal_buffers

    memory, address = backing(PAGE_SIZE)
    view = (ctypes.c_char * PAGE_SIZE).from_address(address)
    with pytest.raises(ValueError, match="cannot wrap"):
        _metal_buffers.no_copy(utils.device, view, 2 * PAGE_SIZE, 0)
    del view
    memory.close()


@pytest.mark.parametrize("data", [5, b"ab"], ids=["an integer", "too few bytes"])
def test_buffer_data_must_hold_the_requested_bytes(utils, data):
    with pytest.raises((TypeError, ValueError)):
        utils.make_buffer_with_data(data, 4)


def test_buffer_data_may_be_any_bytes_like_object(utils):
    buffer = utils.make_buffer_with_data(bytearray(b"\x00\x01\x02\x03"), 4)
    assert bytes(buffer.contents().as_buffer(4)) == b"\x00\x01\x02\x03"
    assert int(buffer.retainCount()) == 1
