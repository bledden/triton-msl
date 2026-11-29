"""CPU dispatch contracts for the whole-block int8 GEMV launch memo.

The fake tensor exposes the same live allocation facts used by the checks. No
shader compilation, Triton backend discovery, or Metal device is needed.
"""

from types import SimpleNamespace

import pytest

from triton_msl.autotuning import _quant_matmul_dispatch as quant
from triton_msl.backend import _launch_memo as memo_module


class Storage:
    def __init__(self, pointer, size):
        self.pointer, self.size = pointer, size

    def data_ptr(self):
        return self.pointer

    def nbytes(self):
        return self.size


class Tensor:
    def __init__(self, pointer, size, width=4, offset=0):
        self.storage = Storage(pointer, size)
        self.width, self.offset = width, offset
        self.device = SimpleNamespace(type="mps")

    @property
    def is_mps(self):
        return self.device.type == "mps"

    def untyped_storage(self):
        return self.storage

    def storage_offset(self):
        return self.offset

    def element_size(self):
        return self.width

    def data_ptr(self):
        return self.storage.pointer + self.offset * self.width


class Runtime:
    def __init__(self):
        self.calls, self.unsupported = [], []

    def is_unsupported(self, source):
        return source in self.unsupported

    def mark_unsupported(self, source):
        self.unsupported.append(source)

    def get_library(self, source):
        return source

    def dispatch(self, library, name, buffers, **launch):
        self.calls.append((library, name, buffers, launch))


DESCRIPTOR = ("gemv", "fast", 0, 1, 2, 3, 4, 5, 6, ((7, 6),), 32, 32, "scalar")


def arguments(n=32, k=64, padded=False):
    ns, ks = ((n + 31) // 32 * 32, (k + 31) // 32 * 32) if padded else (n, k)
    return [
        Tensor(1000, ks * 4),
        Tensor(2000, (ns - 1) * k + ks, 1),
        Tensor(3000, ns * 4),
        Tensor(4000, ns * 4),
        Tensor(5000, ns * 4),
        n,
        k,
        k,
    ]


@pytest.fixture
def harness(monkeypatch):
    monkeypatch.setattr(memo_module, "_TENSORS", (Tensor,))
    monkeypatch.setattr(memo_module, "ENABLED", True)
    monkeypatch.setattr(memo_module, "VERIFY", False)
    monkeypatch.setattr(memo_module, "DIAG", True)
    memo_module.reset_diagnostics()
    counts = dict(storage=0, overlap=0)
    for label, name in (("storage", "_inside_storage"), ("overlap", "_output_meets_operand")):
        original = getattr(quant, name)

        def counted(*args, _label=label, _original=original):
            counts[_label] += 1
            return _original(*args)

        monkeypatch.setattr(quant, name, counted)
    runtime = Runtime()
    memo = memo_module.LaunchMemo("test_gemv", "quant_gemv")

    def launch(args, **kwargs):
        return quant.dispatch_quant_matmul(
            runtime, DESCRIPTOR, args, grid=kwargs.pop("grid", ((args[5] + 31) // 32, 1, 1)), memo=memo, **kwargs
        )

    return launch, runtime, memo, counts


def test_repeated_whole_block_launch_skips_checks(harness):
    launch, runtime, memo, counts = harness
    args = arguments()
    assert launch(args) and launch(args) and launch(args)
    assert counts == dict(storage=1, overlap=1)
    assert len(memo.entries) == 1 and len(runtime.calls) == 3
    assert all(call[1] == "int8_gemv" and call[2][-2:] == [64, 32] for call in runtime.calls)


def test_changed_offset_and_storage_are_rechecked(harness):
    launch, runtime, memo, counts = harness
    args = arguments()
    args[0].storage.size += 16
    assert launch(args) and launch(args)
    args[0].offset = 4
    assert launch(args) and launch(args)
    args[0].storage.size -= 4
    for _ in range(2):
        reason = []
        assert not launch(args, decline=reason)
        assert "storage" in reason[0]
    assert counts == dict(storage=4, overlap=2)
    assert len(runtime.calls) == 4 and len(memo.entries) == 2


@pytest.mark.parametrize("bad_role", range(5))
def test_each_undersized_role_refuses_every_time(harness, bad_role):
    launch, runtime, memo, counts = harness
    args = arguments()
    args[bad_role].storage.size -= 1
    assert not launch(args) and not launch(args)
    assert counts["storage"] == 2 and not memo.entries and not runtime.calls


def test_alias_refusal_is_not_remembered_and_apart_views_pass(harness):
    launch, runtime, memo, counts = harness
    args = arguments()
    args[0].storage.size = 512
    args[2].storage = args[0].storage
    assert not launch(args) and not launch(args)
    assert not memo.entries and not runtime.calls
    args[2].offset = 64
    assert launch(args) and launch(args)
    args[2].offset = 0
    assert not launch(args)
    assert counts == dict(storage=4, overlap=4) and len(runtime.calls) == 2


def test_cold_key_is_read_again_before_remembering(harness, monkeypatch):
    launch, runtime, memo, counts = harness
    args = arguments()
    original = quant._inside_storage
    changed = []

    def rebind(cells):
        if not changed:
            changed.append(True)
            args[0].storage.pointer += 10000
        return original(cells)

    monkeypatch.setattr(quant, "_inside_storage", rebind)
    assert launch(args) and not memo.entries
    assert launch(args) and launch(args)
    assert len(memo.entries) == 1 and counts == dict(storage=2, overlap=2)
    assert len(runtime.calls) == 3


@pytest.mark.parametrize(
    "n,k,padded,name,extents",
    [
        (31, 64, True, "int8_gemv", [64, 32]),
        (31, 64, False, "int8_gemv", [64, 31]),
        (32, 36, True, "int8_matmul_pergroup", [1, 32, 64]),
        (32, 36, False, "int8_gemv", [36, 32]),
    ],
)
def test_tails_always_take_existing_rounded_or_clipped_checks(harness, n, k, padded, name, extents):
    launch, runtime, memo, counts = harness
    args = arguments(n, k, padded)
    assert launch(args) and launch(args)
    assert not memo.entries and counts["storage"] >= 2 and counts["overlap"] == 2
    assert all(call[1] == name for call in runtime.calls)
    buffers = runtime.calls[-1][2]
    assert (buffers[5:8] if name == "int8_matmul_pergroup" else buffers[-2:]) == extents


@pytest.mark.parametrize("unsupported", ["subclass", "cpu", "disabled"])
def test_unreviewed_inputs_bypass(harness, monkeypatch, unsupported):
    launch, runtime, memo, counts = harness
    args = arguments()
    if unsupported == "subclass":

        class OtherTensor(Tensor):
            pass

        args[0] = OtherTensor(1000, 256)
    elif unsupported == "cpu":
        args[0].device.type = "cpu"
    else:
        monkeypatch.setattr(memo_module, "ENABLED", False)
    assert launch(args) and launch(args)
    assert counts == dict(storage=2, overlap=2) and not memo.entries


def test_invalid_grid_and_stride_never_dispatch(harness):
    launch, runtime, memo, counts = harness
    args = arguments()
    assert launch(args)
    assert not launch(args, grid=(2, 1, 1))
    args[7] -= 1
    assert not launch(args)
    assert len(runtime.calls) == 1 and counts == dict(storage=1, overlap=1)


@pytest.mark.parametrize("name,answer", [("_inside_storage", False), ("_output_meets_operand", True)])
def test_verify_disagreement_escapes_without_poisoning_shader(harness, monkeypatch, name, answer):
    launch, runtime, memo, counts = harness
    args = arguments()
    assert launch(args)
    monkeypatch.setattr(memo_module, "VERIFY", True)
    monkeypatch.setattr(quant, name, lambda *args: answer)
    with pytest.raises(memo_module.LaunchMemoDisagreement):
        launch(args)
    assert len(runtime.calls) == 1 and runtime.unsupported == []


def test_role_rebinding_cannot_reuse_a_warm_proof(harness):
    launch, runtime, memo, counts = harness
    args = arguments()
    assert launch(args) and launch(args)
    # The weight allocation is large enough for output; the output allocation
    # is too small for weight. Role order must remain part of the key.
    args[1], args[2] = args[2], args[1]
    assert not launch(args) and not launch(args)
    assert len(runtime.calls) == 2 and counts["storage"] == 3


def test_element_width_changes_the_available_room_at_an_offset(harness):
    launch, runtime, memo, counts = harness
    args = arguments()
    args[0].storage.size += 16
    args[0].offset = 4
    assert launch(args) and launch(args)
    # Same storage and element offset, but eight-byte elements move the live
    # pointer beyond the four-byte padding used by the remembered proof.
    args[0].width = 8
    assert not launch(args) and not launch(args)
    assert len(runtime.calls) == 2 and counts["storage"] == 3


def test_changed_extents_take_a_new_proof(harness):
    launch, runtime, memo, counts = harness
    args = arguments()
    for tensor in args[:5]:
        tensor.storage.size *= 4
    assert launch(args) and launch(args)
    args[5] = 64
    assert launch(args) and launch(args)
    args[6] = args[7] = 128
    assert launch(args) and launch(args)
    assert len(runtime.calls) == 6 and counts == dict(storage=3, overlap=3)


def test_verify_control_rechecks_a_passing_hit(harness, monkeypatch):
    launch, runtime, memo, counts = harness
    args = arguments()
    assert launch(args)
    monkeypatch.setattr(memo_module, "VERIFY", True)
    assert launch(args)
    assert counts == dict(storage=2, overlap=2)
    assert len(memo.entries) == 1 and len(runtime.calls) == 2


def test_absent_memo_control_checks_every_launch(harness):
    _, runtime, memo, counts = harness
    args = arguments()
    for _ in range(2):
        assert quant.dispatch_quant_matmul(runtime, DESCRIPTOR, args, grid=(1, 1, 1))
    assert counts == dict(storage=2, overlap=2)
    assert not memo.entries and len(runtime.calls) == 2
