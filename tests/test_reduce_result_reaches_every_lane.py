"""The result of a whole-tile reduction reaches every lane, on every trip of a loop.

A reduction of a one-dimensional tile to one value ends in threadgroup memory: the lanes
combine their values into slot 0 and every lane reads the result from there. In a loop the
same slot carries each trip's result, and the lane that owns slot 0 writes its next value
into it as soon as the next trip starts. Every lane therefore has to read before any lane
goes on. The 64-bit integer reduction and the three-value (Welford) reduction had a barrier
before that read and none after it: the same shape as the scalar atomic's returned value
(tests/test_scalar_atomic_result_reaches_every_lane.py), whose 32-bit siblings here already
close the read with a barrier.

The first test reads the shader. The others launch each kernel many times, with an input
that changes on every trip, and require the source's answer in every lane every time; the
kernels with two reductions and no loop are controls for a second reduction staged in the
same memory.
"""

import re

import numpy as np
import pytest
import torch
import triton
import triton.language as tl

import triton_msl  # noqa: F401

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires actual Metal")

PAD = 37
SENTINEL = -77
LAUNCHES = 1500
TRIPS = 3


@triton.jit
def _sum64_in_a_loop(X, Q, BLOCK: tl.constexpr):
    w = tl.arange(0, BLOCK)
    x = tl.load(X + w)
    acc = tl.zeros([BLOCK], tl.int64)
    for k in range(3):
        acc += tl.sum(x * (k + 1) + k, axis=0)
    tl.store(Q + w, acc)


@triton.jit
def _max64_in_a_loop(X, Q, BLOCK: tl.constexpr):
    w = tl.arange(0, BLOCK)
    x = tl.load(X + w)
    acc = tl.zeros([BLOCK], tl.int64)
    for k in range(3):
        acc += tl.max(x * (k + 1) - k, axis=0)
    tl.store(Q + w, acc)


@triton.jit
def _sum64_twice(X, Q, BLOCK: tl.constexpr):
    w = tl.arange(0, BLOCK)
    x = tl.load(X + w)
    first = tl.sum(x, axis=0)
    second = tl.sum(x * 3 + 1, axis=0)
    tl.store(Q + w, tl.zeros([BLOCK], tl.int64) + first + second * 7)


@triton.jit
def _welford_combine(mean_a, m2_a, w_a, mean_b, m2_b, w_b):
    delta = mean_b - mean_a
    w = w_a + w_b
    ratio = tl.where(w == 0.0, 0.0, w_b / w)
    mean = mean_a + delta * ratio
    m2 = m2_a + m2_b + delta * delta * w_a * ratio
    return mean, m2, w


@triton.jit
def _welford_in_a_loop(X, Q, BLOCK: tl.constexpr):
    w = tl.arange(0, BLOCK)
    x = tl.load(X + w)
    acc = tl.zeros([BLOCK], tl.float32)
    for k in range(3):
        v = x * (k + 1) + k
        mean, m2, weight = tl.reduce(
            (v, tl.full((BLOCK,), 0.0, tl.float32), tl.full((BLOCK,), 1.0, tl.float32)), 0, _welford_combine
        )
        acc += mean + m2 * 0.001 + weight
    tl.store(Q + w, acc)


@triton.jit
def _welford_twice(X, Q, BLOCK: tl.constexpr):
    w = tl.arange(0, BLOCK)
    x = tl.load(X + w)
    zero = tl.full((BLOCK,), 0.0, tl.float32)
    one = tl.full((BLOCK,), 1.0, tl.float32)
    mean_a, m2_a, weight_a = tl.reduce((x, zero, one), 0, _welford_combine)
    mean_b, m2_b, weight_b = tl.reduce((x * 3 + 1, zero, one), 0, _welford_combine)
    tl.store(Q + w, tl.zeros([BLOCK], tl.float32) + mean_a + m2_a * 0.001 + weight_a + mean_b * 7 + weight_b)


def _values(block, dtype):
    # No two lanes hold the same value, and no partial result of a few lanes is the whole one.
    return (np.arange(block, dtype=np.int64) * 3 + 5).astype(dtype)


def _sum64(x):
    return sum(int((x * (k + 1) + k).sum()) for k in range(TRIPS))


def _max64(x):
    return sum(int((x * (k + 1) - k).max()) for k in range(TRIPS))


def _moments(v):
    v = v.astype(np.float64)
    return v.mean(), ((v - v.mean()) ** 2).sum(), float(v.size)


def _welford_loop(x):
    total = 0.0
    for k in range(TRIPS):
        mean, m2, weight = _moments(x.astype(np.float64) * (k + 1) + k)
        total += mean + m2 * 0.001 + weight
    return total


def _welford_two(x):
    mean_a, m2_a, weight_a = _moments(x)
    mean_b, _, weight_b = _moments(x.astype(np.float64) * 3 + 1)
    return mean_a + m2_a * 0.001 + weight_a + mean_b * 7 + weight_b


# kernel, element type, what every lane stores, the shared slot's name in the shader
CASES = {
    "64-bit sum in a loop": (_sum64_in_a_loop, np.int64, _sum64, "red64_"),
    "64-bit maximum in a loop": (_max64_in_a_loop, np.int64, _max64, "red64_"),
    "64-bit sum twice, no loop": (
        _sum64_twice,
        np.int64,
        lambda x: int(x.sum()) + int((x * 3 + 1).sum()) * 7,
        "red64_",
    ),
    "Welford in a loop": (_welford_in_a_loop, np.float32, _welford_loop, "shared_"),
    "Welford twice, no loop": (_welford_twice, np.float32, _welford_two, "shared_"),
}
BLOCKS = (64, 1024)
GRID = [(name, block) for name in CASES for block in BLOCKS]


def _launch(kernel, dtype, block):
    x = torch.from_numpy(_values(block, dtype)).to("mps")
    q = torch.from_numpy(np.full(block + PAD, SENTINEL, dtype=dtype)).to("mps")
    kernel[(1,)](x, q, BLOCK=block)
    return q.cpu().numpy()


def _shaders(kernel):
    found = []
    for cache in kernel.device_caches.values():
        for compiled in cache[0].values():
            text = getattr(compiled, "asm", {}).get("msl")
            if text:
                found.append(text if isinstance(text, str) else text.decode())
    return found


@pytest.mark.parametrize("name,block", GRID)
def test_every_thread_meets_a_barrier_after_reading_the_reduced_value(name, block):
    kernel, dtype, _, slot = CASES[name]
    _launch(kernel, dtype, block)
    shaders = [text for text in _shaders(kernel) if slot in text]
    assert shaders, f"the kernel reduces a whole tile, so its shader stages the result in {slot}"
    # Every lane declares its copy of the result from slot 0 of the staging array.
    read = re.compile(r"\w+ \w+ = (" + slot + r"\w*)\[0\];")
    for text in shaders:
        lines = [line.strip() for line in text.splitlines()]
        reads = [i for i, line in enumerate(lines) if read.fullmatch(line)]
        assert reads, text
        for i in reads:
            # The slots of one result are read one after another; a barrier closes the group.
            last = i
            while read.fullmatch(lines[last + 1]):
                last += 1
            assert lines[last + 1].startswith("threadgroup_barrier("), (
                "no barrier after the read",
                lines[i : last + 2],
            )


@pytest.mark.parametrize("name,block", GRID)
def test_every_launch_gives_the_source_answer(name, block):
    kernel, dtype, answer, _ = CASES[name]
    x = _values(block, dtype)
    lane = answer(x)
    wrong = []
    for launch in range(LAUNCHES):
        q = _launch(kernel, dtype, block)
        body, pad = q[:block], q[block:]
        if dtype == np.int64:
            good = bool((body == lane).all())
        else:
            good = bool((body == body[0]).all()) and abs(float(body[0]) - lane) <= 2e-5 * abs(lane)
        if not good or not (pad == SENTINEL).all():
            values, counts = np.unique(body, return_counts=True)
            wrong.append((launch, dict(list(zip(values.tolist(), counts.tolist()))[:6])))
    assert not wrong, f"{len(wrong)} of {LAUNCHES} launches differ from the source ({lane}); first: {wrong[:3]}"
