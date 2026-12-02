"""The value a scalar atomic returns reaches every lane, on every trip of a loop.

A scalar atomic runs on one thread of the program. That thread puts the value the
atomic returned in threadgroup memory and every other thread reads it from there. In a
loop the same cell carries each trip's value, so the thread that runs the atomic must
not start the next trip until every thread has read this one. The shader used to have
a barrier before the read and none after it, and a launch of
``scalar_exchange_in_a_loop_used`` then gave some lanes a later trip's value: about one
launch in ten at 1,024 lanes and one in two hundred at 64 on an M4 Max.

The first tests read the shader: after each read of the shared cell every thread meets
a barrier before anything else. The others launch each kernel many times and require
the source's answer every time; the kernels without a loop are controls.
"""

import re

import numpy as np
import pytest
import torch
import triton
import triton.language as tl

import triton_msl  # noqa: F401

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires actual Metal")

DEVICES = ["mps", "cpu"]
PAD = 37
SENTINEL = -77
LAUNCHES = 1500


@triton.jit
def _exchange_in_a_loop(S, Q, BLOCK: tl.constexpr):
    w = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], tl.int32)
    for k in range(3):
        acc += tl.atomic_xchg(S, 5 + k)
    tl.store(Q + w, acc)


@triton.jit
def _compare_and_swap_in_a_loop(S, Q, BLOCK: tl.constexpr):
    w = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], tl.int32)
    for k in range(3):
        acc += tl.atomic_cas(S, 3 + k, 4 + k)
    tl.store(Q + w, acc)


@triton.jit
def _maximum_in_a_loop(S, Q, BLOCK: tl.constexpr):
    w = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], tl.int32)
    for k in range(3):
        acc += tl.atomic_max(S, 10 + k)
    tl.store(Q + w, acc)


@triton.jit
def _add_in_a_loop(S, Q, BLOCK: tl.constexpr):
    w = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], tl.int32)
    for k in range(3):
        acc += tl.atomic_add(S, 2 + k)
    tl.store(Q + w, acc)


@triton.jit
def _exchange_twice(S, Q, BLOCK: tl.constexpr):
    w = tl.arange(0, BLOCK)
    first = tl.atomic_xchg(S, 5)
    second = tl.atomic_xchg(S, 6)
    tl.store(Q + w, tl.zeros([BLOCK], tl.int32) + first + second * 10)


# kernel, the cell afterwards, what every lane stores, the blocks it is launched with
CASES = {
    "exchange in a loop": (_exchange_in_a_loop, 7, 3 + 5 + 6, (2, 64, 1024)),
    "compare and swap in a loop": (_compare_and_swap_in_a_loop, 6, 3 + 4 + 5, (2, 64, 1024)),
    "maximum in a loop": (_maximum_in_a_loop, 12, 3 + 10 + 11, (2, 64, 1024)),
    # An addition is refused once the block reaches the thread count; below it, it runs once a trip.
    "add in a loop": (_add_in_a_loop, 3 + 2 + 3 + 4, 3 + 5 + 8, (2, 64)),
    "exchange twice, no loop": (_exchange_twice, 6, 3 + 5 * 10, (2, 64, 1024)),
}
GRID = [(name, block) for name, case in CASES.items() for block in case[3]]


def _launch(kernel, device, block):
    s = torch.from_numpy(np.array([3, SENTINEL, SENTINEL], dtype=np.int32)).to(device)
    q = torch.from_numpy(np.full(block + PAD, SENTINEL, dtype=np.int32)).to(device)
    kernel[(1,)](s, q, BLOCK=block)
    return s.cpu().numpy(), q.cpu().numpy()


def _shaders(kernel):
    """The Metal source of every specialization of ``kernel`` compiled so far."""
    found = []
    for cache in kernel.device_caches.values():
        for compiled in cache[0].values():
            text = getattr(compiled, "asm", {}).get("msl")
            if text:
                found.append(text if isinstance(text, str) else text.decode())
    return found


@pytest.mark.parametrize("name,block", GRID)
def test_every_thread_meets_a_barrier_after_reading_the_shared_value(name, block):
    kernel = CASES[name][0]
    _launch(kernel, "mps", block)
    shaders = [text for text in _shaders(kernel) if "_single_result_" in text]
    assert shaders, "the kernel has a scalar atomic, so its shader has a shared cell for the returned value"
    for text in shaders:
        lines = [line.strip() for line in text.splitlines()]
        reads = [
            i for i, line in enumerate(lines) if re.fullmatch(r"\w+ = \(\w+\)atomic\w*_single_result_\d+\[0\];", line)
        ]
        assert reads, text
        # Each atomic keeps its own cell: a later pass over the lanes reads every one of them again.
        cells = re.findall(r"threadgroup \w+ (atomic\w*_single_result_\d+)\[1\];", text)
        read_cells = {re.search(r"atomic\w*_single_result_\d+", lines[i]).group() for i in reads}
        assert len(cells) == len(set(cells))
        assert set(cells) == read_cells
        if kernel is _exchange_twice:
            assert len(cells) == 2, "the two scalar exchanges must keep separate return values"
        for i in reads:
            assert lines[i - 1].startswith("threadgroup_barrier("), ("no barrier before the read", lines[i - 2 : i + 1])
            assert lines[i + 1].startswith("threadgroup_barrier("), ("no barrier after the read", lines[i : i + 3])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name,block", GRID)
def test_every_launch_gives_the_source_answer(name, block, device):
    kernel, cell, lane, _ = CASES[name]
    want = np.full(block + PAD, SENTINEL, dtype=np.int32)
    want[:block] = lane
    wrong = []
    for launch in range(LAUNCHES):
        s, q = _launch(kernel, device, block)
        if s.tolist() != [cell, SENTINEL, SENTINEL] or not np.array_equal(q, want):
            values, counts = np.unique(q[:block], return_counts=True)
            wrong.append((launch, s.tolist(), dict(zip(values.tolist(), counts.tolist()))))
    assert not wrong, f"{len(wrong)} of {LAUNCHES} launches differ from the source; first: {wrong[:3]}"
