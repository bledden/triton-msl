"""The launch memo keys tell an exact type by identity and never ask a caller's class whether it equals one.

Each key gives up (None: the launch takes its check) on a value whose type it was not
reviewed for. The gates used membership (``type(value) in (int, bool, float)``), which
falls back to ``==`` between types and so runs a metaclass's ``__eq__``: caller code on
the launch path, and a class that answers True is taken for the built-in. Here a
metaclass records every comparison it is asked for. No key may ask it anything, an
impostor that answers True has no key either, and the ordinary launches still have
theirs. Device-free: the MPS-only keys are given a stand-in tensor type.
"""

import types

import pytest
import torch

from triton_msl.backend import _launch_memo

asked = []


class Observe(type):
    """Records a comparison and declines to answer it."""

    def __eq__(cls, other):
        asked.append(cls.__name__)
        return NotImplemented

    __hash__ = type.__hash__


class Claim(type):
    """Says its class equals the built-in it derives from, and hashes like it."""

    def __eq__(cls, other):
        asked.append(cls.__name__)
        return other is cls.__mro__[1] or other is cls

    def __hash__(cls):
        return hash(cls.__mro__[1])


class _Storage:
    def data_ptr(self):
        return 1024

    def nbytes(self):
        return 64


class _Device(metaclass=type):
    """A stand-in for an exact MPS tensor: the keys read these six facts and nothing else."""

    is_mps = True
    device = types.SimpleNamespace(type="mps")

    def untyped_storage(self):
        return _Storage()

    def storage_offset(self):
        return 0

    def element_size(self):
        return 4

    def data_ptr(self):
        return 1024


def _family(meta):
    class Int(int, metaclass=meta):
        pass

    class Sequence(list, metaclass=meta):
        pass

    class Tensor(_Device, metaclass=meta):
        pass

    return Int, Sequence, Tensor


@pytest.fixture
def stand_in(monkeypatch):
    monkeypatch.setattr(_launch_memo, "ENABLED", True)
    monkeypatch.setattr(_launch_memo, "_TENSORS", (_Device,))
    monkeypatch.setattr(_launch_memo, "_LANE_TENSORS", (_Device, torch.nn.Parameter))
    del asked[:]
    return [_Device(), _Device(), _Device()]


def _cases(meta, roles):
    Int, Sequence, Tensor = _family(meta)
    proof = lambda arguments, indices=(0, 1, 2): _launch_memo.matmul_proof_key(  # noqa: E731
        (0, 0, indices),
        arguments,
        ["*fp32"] * 3 + ["i32"] * (len(arguments) - 3),
        [None] * 3 + [bytes(4)] * (len(arguments) - 3),
        (1, 1, 1),
    )
    return {
        "tensor facts": lambda: _launch_memo.tensor_facts(Tensor()),
        "lane order tensor": lambda: _launch_memo.lane_order_key([Tensor(), 4], (1, 1, 1)),
        "matmul proof scalar": lambda: proof(roles + [Int(3)]),
        "matmul proof role tensor": lambda: proof([Tensor(), roles[1], roles[2]]),
        "matmul proof role container": lambda: proof(roles, Sequence([0, 1, 2])),
        "overlap scalar": lambda: _launch_memo.overlap_key(roles + [Int(3), 4, 5], (3, 4, 5)),
        "overlap tensor": lambda: _launch_memo.overlap_key([roles[0], Tensor(), roles[2], 3, 4, 5], (3, 4, 5)),
        "quant gemv tensor": lambda: _launch_memo.quant_gemv_key([roles[0], Tensor()], 4, 4),
    }


CASES = sorted(_cases(Observe, [None] * 3))


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize(
    "meta", [Observe, Claim], ids=["a class that records comparisons", "a class that claims to be the built-in"]
)
def test_an_unreviewed_type_has_no_key_and_is_never_asked(case, meta, stand_in):
    assert _cases(meta, stand_in)[case]() is None
    assert asked == []


@pytest.mark.parametrize("case", CASES)
def test_a_plain_subclass_has_no_key(case, stand_in):
    assert _cases(type, stand_in)[case]() is None


def test_the_ordinary_launches_keep_their_keys(stand_in):
    roles = stand_in
    assert _launch_memo.tensor_facts(roles[0]) == ("mps", 1024, 64, 0, 4, 1024)
    assert _launch_memo.quant_gemv_key(roles, 4, 4) is not None
    assert _launch_memo.overlap_key(roles + [4, True, 6], (3, 4, 5)) is not None
    for indices in ((0, 1, 2), [0, 1, 2]):
        key = _launch_memo.matmul_proof_key(
            (0, 0, indices),
            roles + [3, True, 0.5],
            ["*fp32"] * 3 + ["i32", "i1", "fp32"],
            [None] * 3 + [bytes(4)] * 3,
            (1, 1, 1),
        )
        assert key is not None
    assert _launch_memo.lane_order_key([roles[0], 4, True, 0.5], (1, 1, 1)) is not None
    assert asked == []


def test_a_parameter_is_a_tensor_for_the_lane_order_key_alone(monkeypatch):
    """The allowance of ``_lane_tensor_types`` survives the identity gate, and stays out of the other keys."""
    monkeypatch.setattr(_launch_memo, "ENABLED", True)
    monkeypatch.setattr(_launch_memo, "_TENSORS", None)
    monkeypatch.setattr(_launch_memo, "_LANE_TENSORS", None)
    plain, parameter = torch.zeros(8), torch.nn.Parameter(torch.zeros(8))
    assert _launch_memo.tensor_facts(plain) is not None
    assert _launch_memo.tensor_facts(parameter) is None
    assert _launch_memo.tensor_facts(parameter, _launch_memo._lane_tensor_types()) is not None
    assert _launch_memo.lane_order_key([plain, parameter, 3], (1, 1, 1)) is not None
    assert _launch_memo.quant_gemv_key([parameter], 4, 4) is None

    class Derived(torch.Tensor):
        pass

    derived = plain.as_subclass(Derived)
    assert _launch_memo.tensor_facts(derived) is None
    assert _launch_memo.lane_order_key([derived], (1, 1, 1)) is None


def test_an_empty_allowance_admits_nothing(monkeypatch):
    monkeypatch.setattr(_launch_memo, "ENABLED", True)
    assert _launch_memo.tensor_facts(torch.zeros(8), ()) is None
