"""The attention scalar check answers the same for every launch, and repacks nothing it can read directly.

``driver._attention_unsigned_scalars_reason`` runs on every attention launch. For a built-in ``int``
argument with a built-in ``str`` declaration and a ``bytes`` payload it compares the value with the
payload's decoded integer instead of packing the value again; anything else, and any replaced packer or
type canonicaliser, takes the per-argument body unchanged. Device-free.
"""

import struct

import pytest

triton = pytest.importorskip("triton")

from triton_msl.backend import _launch_signature as sig  # noqa: E402
from triton_msl.backend import driver  # noqa: E402

TAGS = ("attention_unsigned_scalars_v1", "attention_signed_cells_v1")


def reference(descriptor, kargs, signatures, scalar_payloads):
    """The check as released before the fast path (scalar part), statement for statement."""
    try:
        if (
            type(descriptor) not in (tuple, list)
            or len(descriptor) != 4
            or descriptor[0] not in TAGS
            or any(
                type(group) not in (tuple, list)
                or any(type(index) is not int or not 0 <= index < len(kargs) for index in group)
                for group in descriptor[1:3]
            )
        ):
            return "the scalar-domain descriptor is missing or malformed"
        from triton_msl.backend._launch_signature import scalar_bytes

        for lowest, group in ((0, descriptor[1]), (-(1 << 31), descriptor[2])):
            for index in group:
                declared = signatures[index]
                if declared not in ("i32", "u32", "i64", "u64"):
                    return f"argument {index} is not an integer argument"
                captured = scalar_payloads[index]
                if type(captured) is not bytes or scalar_bytes(kargs[index], declared) != captured:
                    return f"argument {index} changed after its captured launch payload"
                value = int.from_bytes(captured, "little", signed=declared.startswith("i"))
                if not lowest <= value < (1 << 31):
                    return (
                        f"argument {index} is {value}; the template reads it as a 32-bit "
                        + ("signed" if lowest else "unsigned")
                        + " value, which is the source's only "
                        + ("inside 32 bits" if lowest else "from 0 to 2**31 - 1")
                        + (". Pass a view with non-negative strides" if value < 0 and not lowest else "")
                    )
        for index, argument in enumerate(kargs):
            if hasattr(argument, "untyped_storage"):
                elements = argument.untyped_storage().nbytes() // argument.element_size()
                before = int(argument.storage_offset())
                after = elements - before
                if descriptor[0] == "attention_signed_cells_v1":
                    if max(before, after) > driver._ATTENTION_SIGNED_CELL_ELEMENTS:
                        return (
                            f"argument {index} has {before} elements of storage before its first one "
                            f"and {after} from it on; the template addresses in 32-bit signed "
                            "arithmetic, at most 2**31 elements either way"
                        )
                elif elements > driver._ATTENTION_TEMPLATE_ELEMENTS:
                    return (
                        f"argument {index} has a storage of {elements} elements; the template "
                        "addresses in 32-bit arithmetic, at most 2**32 elements"
                    )
                elif before and after > driver._ATTENTION_TEMPLATE_VIEW_ELEMENTS:
                    return (
                        f"argument {index} is a view {before} elements into its storage with {after} "
                        "from its first one on; a 32-bit offset that wraps would land inside that "
                        "storage, where the template addresses past it. Pass a tensor that starts its "
                        "storage, or a view with at most 2**30 elements from its first one on"
                    )
        return None
    except Exception as exc:
        return f"the scalar domain could not be evaluated ({type(exc).__name__})"


CODES = {"i32": "<i", "u32": "<I", "i64": "<q", "u64": "<Q"}


def pack(value, declared):
    return struct.pack(CODES[declared], value)


class Whole(int):
    pass


class Name(str):
    pass


class Raw(bytes):
    pass


EDGES = (0, 1, 7, 2**31 - 1, 2**31, 2**32 - 1, 2**32, 2**63 - 1, -1, -(2**31), -(2**31) - 1, -(2**63))


def cases():
    out = []
    for tag in TAGS:
        for group in (1, 2):
            for declared in CODES:
                for value in EDGES:
                    try:
                        payload = pack(value, declared)
                    except struct.error:
                        payload = b"\0" * struct.calcsize(CODES[declared])
                    descriptor = [tag, [0], [], None] if group == 1 else [tag, [], [0], None]
                    base = (descriptor, [value], [declared], [payload])
                    out.append(base)
                    out.append((descriptor, [value], [declared], [payload + b"\0"]))  # wrong width
                    out.append((descriptor, [value], [declared], [payload[:-1]]))
                    out.append((descriptor, [value + 1], [declared], [payload]))  # changed after capture
                    out.append((descriptor, [value], [declared], [bytearray(payload)]))
                    out.append((descriptor, [value], [declared], [Raw(payload)]))
                    out.append((descriptor, [value], [declared], [None]))
                    out.append((descriptor, [Whole(value)], [declared], [payload]))
                    out.append((descriptor, [value], [Name(declared)], [payload]))
                    out.append((descriptor, [float(value) if abs(value) < 2**53 else 0.5], [declared], [payload]))
    for value in (True, False):
        for declared in CODES:
            out.append(
                (["attention_unsigned_scalars_v1", [0], [], None], [value], [declared], [pack(int(value), declared)])
            )
    out += [
        (["attention_unsigned_scalars_v1", [0], [], None], [3], ["fp32"], [struct.pack("<f", 3)]),
        (["attention_unsigned_scalars_v1", [0], [], None], [3], ["i16"], [struct.pack("<h", 3)]),
        (["attention_unsigned_scalars_v1", [0], [], None], [3], [("i32",)], [pack(3, "i32")]),
        (["attention_unsigned_scalars_v1", [0], [], None], [3], [None], [pack(3, "i32")]),
        (
            ["attention_unsigned_scalars_v1", [0, 1, 2], [3], None],
            [5, 6, 2**31, -4],
            ["i32", "u32", "i64", "i32"],
            [pack(5, "i32"), pack(6, "u32"), pack(2**31, "i64"), pack(-4, "i32")],
        ),
        (
            ["attention_unsigned_scalars_v1", [0, 1], [], None],
            [5, 6],
            ["i32", "i32"],
            [pack(5, "i32")],
        ),  # short payload list
        (["attention_unsigned_scalars_v1", [0, 1], [], None], [5, 6], ["i32"], [pack(5, "i32"), pack(6, "i32")]),
        (["attention_unsigned_scalars_v1", [0, 2], [], None], [5, 6], ["i32", "i32"], [pack(5, "i32"), pack(6, "i32")]),
        (["attention_unsigned_scalars_v1", [True], [], None], [5, 6], ["i32", "i32"], [pack(5, "i32"), pack(6, "i32")]),
        (["other_tag", [0], [], None], [5], ["i32"], [pack(5, "i32")]),
        (("attention_signed_cells_v1", (0,), (), None), [5], ["i32"], [pack(5, "i32")]),
        (None, [5], ["i32"], [pack(5, "i32")]),
    ]
    out += malformed_descriptors() + storages()
    return out


class Store:
    def __init__(self, nbytes):
        self._nbytes = nbytes

    def nbytes(self):
        return self._nbytes


class Tensorish:
    """What the storage loop reads of a tensor: its storage's bytes, its element size, its offset."""

    def __init__(self, elements, before=0, size=4):
        self._elements, self._before, self._size = elements, before, size

    def untyped_storage(self):
        return Store(self._elements * self._size)

    def element_size(self):
        return self._size

    def storage_offset(self):
        return self._before


class Unreadable:
    def untyped_storage(self):
        raise RuntimeError("no storage")


class WholeWithStorage(int):
    """An integer subclass is not a built-in int: its storage is still read."""

    def untyped_storage(self):
        return Store((2**32 + 1) * 4)

    def element_size(self):
        return 4

    def storage_offset(self):
        return 0


def malformed_descriptors():
    tag = "attention_unsigned_scalars_v1"
    good = ([5, 6], ["i32", "i32"], [pack(5, "i32"), pack(6, "i32")])
    late = ([2**31, 6], ["i32", "i32"], [b"\0" * 4, pack(6, "i32")])  # argument 0 would be refused first
    out = []
    for groups in (
        ([0], None), (None, [0]), ([0], {}), ("0", []), ([0], {1}), ({0: 1}, []),
        ([-1], []), ([2], []), ([0.0], []), ([0, 1, 2], []), ([], [-1]), ([], [2]), ([], [1.0]), ([], [False]),
        ([0], [1, None]), ([[0]], []), ((0, 1), (1,)), ((0,), [1]), ([], []), ([0, 0, 1], [1, 0]),
    ):  # fmt: skip
        for rest in (good, late):
            out.append(([tag, groups[0], groups[1], None], *rest))
    for descriptor in (
        [tag, [0], []],
        [tag, [0], [], None, None],
        [tag],
        [],
        (tag, [0], [1], None),
        "abcd",
        4,
        {0: tag},
    ):
        out.append((descriptor, *good))
    out.append(([tag, [0], [], None], 5, ["i32"], [pack(5, "i32")]))  # arguments without a length
    out.append(([tag, [], [], None], iter([5]), [], []))  # no index, arguments that only iterate
    return out


def storages():
    out = []
    for tag in TAGS:
        for other in (
            Tensorish(2**32), Tensorish(2**32 + 1), Tensorish(2**30 + 8, before=8), Tensorish(2**30 + 9, before=8),
            Tensorish(2**31 + 1), Tensorish(2**32, before=2**31), Tensorish(2**32 + 1, before=2**31),
            Tensorish(2**32 + 2, before=2**31 + 1), Tensorish(16, before=2**31 + 1), Tensorish(16, before=2**33),
            Tensorish(16, size=0), Tensorish(16, before=3.0), Tensorish(0), Unreadable(), WholeWithStorage(5),
            None, 2.5, True, "text", object(),
        ):  # fmt: skip
            for kargs in ([5, other], [other, 5], [5, Tensorish(64), other, 7]):
                position = kargs.index(5)
                descriptor = [tag, [position], [], None]
                signatures = ["i32" if value == 5 and type(value) is int else "*fp32" for value in kargs]
                payloads = [pack(5, "i32") if type(value) is int else None for value in kargs]
                out.append((descriptor, kargs, signatures, payloads))
    return out


def test_every_case_answers_as_the_per_argument_body_does():
    checked = refused = 0
    for descriptor, kargs, signatures, payloads in cases():
        expected = reference(descriptor, kargs, signatures, payloads)
        assert driver._attention_unsigned_scalars_reason(descriptor, kargs, signatures, payloads) == expected, (
            descriptor,
            kargs,
            signatures,
            payloads,
        )
        checked += 1
        refused += expected is not None
    assert checked > 1100 and 0 < refused < checked


LAUNCH = (
    ["attention_unsigned_scalars_v1", list(range(14)), [], None],
    [64, 1, 512, 4, 32768, 64, 1, 512, 4, 32768, 64, 512, 8, 1],
    ["i32"] * 14,
)


def launch():
    descriptor, kargs, signatures = LAUNCH
    return descriptor, list(kargs), list(signatures), [pack(v, "i32") for v in kargs]


class CountingStruct:
    def __init__(self):
        self.packs = 0

    def pack(self, *args):
        self.packs += 1
        return struct.pack(*args)

    def __getattr__(self, name):
        return getattr(struct, name)


def test_built_in_integers_are_not_packed_again(monkeypatch):
    counter = CountingStruct()
    monkeypatch.setattr(sig, "struct", counter)
    assert driver._attention_unsigned_scalars_reason(*launch()) is None
    assert counter.packs == 0


def test_an_integer_subclass_is_still_packed(monkeypatch):
    counter = CountingStruct()
    monkeypatch.setattr(sig, "struct", counter)
    descriptor, kargs, signatures, payloads = launch()
    kargs[3] = Whole(kargs[3])
    assert driver._attention_unsigned_scalars_reason(descriptor, kargs, signatures, payloads) is None
    assert counter.packs == 1


def test_a_replaced_packer_is_called_for_every_argument(monkeypatch):
    calls = []
    original = sig.scalar_bytes

    def packer(value, declared):
        calls.append((value, declared))
        answer = original(value, declared)
        return b"\xff" * len(answer) if len(calls) == 20 else answer

    monkeypatch.setattr(sig, "scalar_bytes", packer)
    descriptor, kargs, signatures, payloads = launch()
    assert driver._attention_unsigned_scalars_reason(descriptor, kargs, signatures, payloads) is None
    assert calls == list(zip(kargs, signatures))
    # Nothing is carried from one check to the next: the second check asks again, and the changed
    # sixth answer of it refuses at that argument.
    assert driver._attention_unsigned_scalars_reason(descriptor, kargs, signatures, payloads) == (
        "argument 5 changed after its captured launch payload"
    )
    assert len(calls) == 20


def test_a_replaced_type_canonicaliser_is_called_for_every_argument(monkeypatch):
    seen = []
    original = sig._canonical_type

    def canonical(ty):
        seen.append(ty)
        return original(ty)

    monkeypatch.setattr(sig, "_canonical_type", canonical)
    assert driver._attention_unsigned_scalars_reason(*launch()) is None
    assert seen == ["i32"] * 14
