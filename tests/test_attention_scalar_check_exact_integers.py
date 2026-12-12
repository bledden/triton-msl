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
        # A negative value under an unsigned declaration, beside the payload a signed reading of it gives.
        (["attention_signed_cells_v1", [], [0], None], [-1], ["u32"], [b"\xff" * 4]),
        (["attention_signed_cells_v1", [], [0], None], [-1], ["u64"], [b"\xff" * 8]),
        (["attention_signed_cells_v1", [], [0], None], [-(2**31)], ["u32"], [b"\0\0\0\x80"]),
        # An index inside the declarations and payloads but past the arguments.
        (["attention_unsigned_scalars_v1", [2], [], None], [5, 6], ["i32"] * 3, [pack(5, "i32")] * 3),
        (["attention_unsigned_scalars_v1", [], [40], None], [5, 6], ["i32"] * 64, [pack(5, "i32")] * 64),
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


# ---- A replaced packer that changes state between arguments ---------------------------------------
#
# The check reads each argument, declaration and payload at that argument's turn, after whatever the
# packer did while it was asked about the earlier ones. A shorter way through the check has to keep
# which values are read, in which order, and which refusal comes first.


def _late_payload(calls, kargs, signatures, payloads):
    if len(calls) == 3:
        payloads[9] = b"\xff\xff\xff\x7f"  # a later argument's payload: refused at 9, never reached before


def _late_value(calls, kargs, signatures, payloads):
    if len(calls) == 2:
        # a later argument leaves the range the template reads, in a width that holds it
        kargs[6], signatures[6], payloads[6] = 2**31, "i64", pack(2**31, "i64")


def _late_declaration(calls, kargs, signatures, payloads):
    if len(calls) == 4:
        signatures[5] = "fp32"  # a later argument stops being an integer argument


def _earlier_value(calls, kargs, signatures, payloads):
    if len(calls) == 8:
        kargs[1], payloads[1] = -5, pack(-5, "i32")  # already passed: never read again


def _two_refusals(calls, kargs, signatures, payloads):
    if len(calls) == 2:
        payloads[11] = None  # would refuse at 11 ...
        kargs[4] = 2**40  # ... but 4 comes first, with a packing refusal


def _shorter(calls, kargs, signatures, payloads):
    if len(calls) == 5:
        del payloads[10:]  # the payload list ends before a later index


def _repaired(calls, kargs, signatures, payloads):
    if len(calls) == 1:
        payloads[3] = b"\0\0\0\0"
    if len(calls) == 3:
        payloads[3] = pack(kargs[3], "i32")  # wrong while 0 to 2 were read, right again at its turn


MUTATIONS = (_late_payload, _late_value, _late_declaration, _earlier_value, _two_refusals, _shorter, _repaired)


def _with_stateful_packer(monkeypatch, check, mutate):
    calls = []
    descriptor, kargs, signatures, payloads = launch()
    original = sig._standard_scalar_bytes

    def packer(value, declared):
        calls.append((value, declared, list(kargs), list(signatures), list(payloads)))
        mutate(calls, kargs, signatures, payloads)
        return original(value, declared)

    with monkeypatch.context() as patch:
        patch.setattr(sig, "scalar_bytes", packer)
        answer = check(descriptor, kargs, signatures, payloads)
    return answer, calls


@pytest.mark.parametrize("mutate", MUTATIONS, ids=lambda fn: fn.__name__.strip("_"))
def test_a_replaced_packer_that_changes_state_between_arguments_is_followed_in_order(monkeypatch, mutate):
    expected = _with_stateful_packer(monkeypatch, reference, mutate)
    before = _gate_statistics()
    observed = _with_stateful_packer(monkeypatch, driver._attention_unsigned_scalars_reason, mutate)
    assert observed == expected
    assert len(expected[1]) >= 2  # the packer was asked, and changed state, in every one of these
    if before is not None:
        after = _native().attention_scalar_statistics()
        assert after["hits"] == before["hits"] and after["misses"] == before["misses"] + 1


def test_the_mutations_cover_a_pass_and_distinct_first_refusals(monkeypatch):
    answers = [_with_stateful_packer(monkeypatch, reference, mutate)[0] for mutate in MUTATIONS]
    assert answers.count(None) == 2 and len(set(answers)) == len(MUTATIONS) - 1


# ---- The native gate (built images only) ----------------------------------------------------------


def _native():
    native = sig._binder_native
    return native if native is not None and hasattr(native, "attention_scalars_gate") else None


def _gate_statistics():
    native = _native()
    if native is None:
        return None
    driver._attention_unsigned_scalars_reason(*launch())  # selects the gate on first use
    return native.attention_scalar_statistics() if driver._ATTENTION_SCALAR_GATE is not None else None


@pytest.fixture
def gate():
    from tests.native_helper_policy import require_selected_native

    require_selected_native(sig._binder_native, "binder")
    native = _native()
    assert native is not None, "the built binder image has no attention scalar gate"
    assert _gate_statistics() is not None, "the attention scalar gate declined its configuration"
    return native


def _counted(native, check, *arguments):
    before = native.attention_scalar_statistics()
    answer = check(*arguments)
    after = native.attention_scalar_statistics()
    return answer, after["hits"] - before["hits"], after["misses"] - before["misses"]


def test_the_gate_takes_the_ordinary_launch_and_packs_nothing(gate, monkeypatch):
    counter = CountingStruct()
    monkeypatch.setattr(sig, "struct", counter)
    for arguments in (launch(), tuple(tuple(part) if type(part) is list else part for part in launch())):
        assert _counted(gate, driver._attention_unsigned_scalars_reason, *arguments) == (None, 1, 0)
    signed = (["attention_signed_cells_v1", [0, 2], (1,), None], [5, -(2**31), 2**31 - 1], ["u32", "i64", "i32"])
    payloads = [pack(v, d) for v, d in zip(signed[1], signed[2])]
    assert _counted(gate, driver._attention_unsigned_scalars_reason, *signed, payloads) == (None, 1, 0)
    assert counter.packs == 0


def test_the_gate_leaves_the_storage_loop_to_the_check(gate):
    descriptor, kargs, signatures, payloads = launch()
    kargs.append(Tensorish(2**32 + 1))
    signatures.append("*fp32")
    payloads.append(None)
    answer, hits, misses = _counted(
        gate, driver._attention_unsigned_scalars_reason, descriptor, kargs, signatures, payloads
    )
    assert (hits, misses) == (1, 0)
    assert answer == reference(descriptor, kargs, signatures, payloads) and "storage of" in answer


def _decline_cases():
    def edit(position, **changes):
        def build():
            descriptor, kargs, signatures, payloads = launch()
            descriptor = list(descriptor)  # launch() shares its descriptor between calls
            parts = {"descriptor": descriptor, "kargs": kargs, "signatures": signatures, "payloads": payloads}
            for name, value in changes.items():
                parts[name][position] = value
            return descriptor, kargs, signatures, payloads

        return build

    cases = {
        "integer subclass": edit(3, kargs=Whole(4)),
        "bool": edit(1, kargs=True),
        "float": edit(1, kargs=1.0),
        "out of range": edit(4, kargs=2**31, payloads=b"\0\0\0\x80"),
        "negative unsigned": edit(4, kargs=-1, payloads=pack(-1, "i32")),
        "beyond 64 bits": edit(4, kargs=2**70),
        "changed value": edit(2, kargs=511),
        "payload width": edit(2, payloads=pack(512, "i64")),
        "payload subclass": edit(2, payloads=Raw(pack(512, "i32"))),
        "payload bytearray": edit(2, payloads=bytearray(pack(512, "i32"))),
        "payload missing": edit(2, payloads=None),
        "declaration subclass": edit(2, signatures=Name("i32")),
        "declaration other": edit(2, signatures="i16"),
        "declaration tuple": edit(2, signatures=("i32",)),
        "wide declaration": edit(2, signatures="u64"),
        "tag": edit(0, descriptor="other"),
        "tag subclass": edit(0, descriptor=Name("attention_unsigned_scalars_v1")),
        "group index bool": edit(1, descriptor=[True]),
        "group index outside": edit(1, descriptor=[14]),
        "group index negative": edit(2, descriptor=[-1]),
        "group set": edit(2, descriptor={1}),
    }

    def short_payloads():
        descriptor, kargs, signatures, payloads = launch()
        return descriptor, kargs, signatures, payloads[:-1]

    def short_signatures():
        descriptor, kargs, signatures, payloads = launch()
        return descriptor, kargs, signatures[:5], payloads

    class Listing(list):
        pass

    def subclassed_arguments():
        descriptor, kargs, signatures, payloads = launch()
        return descriptor, Listing(kargs), signatures, payloads

    def long_descriptor():
        descriptor, kargs, signatures, payloads = launch()
        return descriptor + [None], kargs, signatures, payloads

    cases.update(
        {
            "short payloads": short_payloads,
            "short signatures": short_signatures,
            "argument list subclass": subclassed_arguments,
            "descriptor arity": long_descriptor,
        }
    )
    return cases


@pytest.mark.parametrize("name", sorted(_decline_cases()))
def test_the_gate_declines_what_it_cannot_read_directly(gate, name):
    build = _decline_cases()[name]
    expected = reference(*build())
    assert _counted(gate, driver._attention_unsigned_scalars_reason, *build()) == (expected, 0, 1)


def test_the_gate_declines_a_replaced_packer_or_canonicaliser(gate, monkeypatch):
    for name in ("scalar_bytes", "_canonical_type"):
        original = getattr(sig, name)
        calls = []

        def replacement(*arguments, _original=original, _calls=calls):
            _calls.append(arguments)
            return _original(*arguments)

        with monkeypatch.context() as patch:
            patch.setattr(sig, name, replacement)
            assert _counted(gate, driver._attention_unsigned_scalars_reason, *launch()) == (None, 0, 1)
        assert len(calls) == 14
    assert _counted(gate, driver._attention_unsigned_scalars_reason, *launch()) == (None, 1, 0)


def test_the_gate_declines_a_packer_whose_code_was_changed_in_place(gate):
    def louder(value, declared_type):
        raise RuntimeError("changed in place")

    original = sig._standard_scalar_bytes.__code__
    sig._standard_scalar_bytes.__code__ = louder.__code__
    try:
        assert _counted(gate, driver._attention_unsigned_scalars_reason, *launch())[1:] == (0, 1)
    finally:
        sig._standard_scalar_bytes.__code__ = original
    assert _counted(gate, driver._attention_unsigned_scalars_reason, *launch()) == (None, 1, 0)


@pytest.mark.parametrize("name", ("EXACT_INTEGER_LAYOUT", "_standard_scalar_bytes", "_standard_canonical_type"))
def test_the_gate_declines_a_replaced_provider_name(gate, monkeypatch, name):
    replacement = dict(sig.EXACT_INTEGER_LAYOUT) if name == "EXACT_INTEGER_LAYOUT" else (lambda *a: None)
    with monkeypatch.context() as patch:
        patch.setattr(sig, name, replacement)
        assert _counted(gate, driver._attention_unsigned_scalars_reason, *launch()) == (None, 0, 1)
    assert _counted(gate, driver._attention_unsigned_scalars_reason, *launch()) == (None, 1, 0)


def test_the_gate_declines_a_replaced_name_the_check_reads(gate, monkeypatch):
    seen = []

    def length(value):
        seen.append(type(value))
        return len(value)

    with monkeypatch.context() as patch:
        patch.setattr(driver, "len", length, raising=False)
        assert _counted(gate, driver._attention_unsigned_scalars_reason, *launch()) == (None, 0, 1)
    assert seen  # the replacement was asked, as the statements it stands in ask it
    with monkeypatch.context() as patch:
        patch.setattr(driver, "_ATTENTION_SCALAR_TAGS", ("attention_unsigned_scalars_v1",))
        assert _counted(gate, driver._attention_unsigned_scalars_reason, *launch()) == (None, 0, 1)
    assert _counted(gate, driver._attention_unsigned_scalars_reason, *launch()) == (None, 1, 0)


def test_the_gate_declines_a_replaced_import_or_module(gate, monkeypatch):
    import builtins
    import sys
    import types

    imported = []
    original = builtins.__import__

    def importer(name, *rest, **named):
        imported.append(name)
        return original(name, *rest, **named)

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", importer)
        assert _counted(gate, driver._attention_unsigned_scalars_reason, *launch()) == (None, 0, 1)
    assert "triton_msl.backend._launch_signature" in imported

    stand_in = types.ModuleType(sig.__name__)
    stand_in.__dict__.update(vars(sig))
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, sig.__name__, stand_in)
        assert _counted(gate, driver._attention_unsigned_scalars_reason, *launch()) == (None, 0, 1)

    asked = []
    with monkeypatch.context() as patch:
        patch.setattr(
            sig,
            "__getattr__",
            lambda name: asked.append(name) or (_ for _ in ()).throw(AttributeError(name)),
            raising=False,
        )
        assert _counted(gate, driver._attention_unsigned_scalars_reason, *launch()) == (None, 0, 1)
    assert asked == ["__path__"]  # what the import statement asks a module for; the gate must not hide it
    assert _counted(gate, driver._attention_unsigned_scalars_reason, *launch()) == (None, 1, 0)


def test_the_gate_declines_while_the_check_is_traced(gate):
    import sys

    lines = []

    def tracer(frame, event, argument):
        if frame.f_code is driver._attention_scalar_statements.__code__:
            lines.append(frame.f_lineno)
            return tracer
        return None

    previous = sys.gettrace()
    sys.settrace(tracer)
    try:
        answer, hits, misses = _counted(gate, driver._attention_unsigned_scalars_reason, *launch())
    finally:
        sys.settrace(previous)
    assert (answer, hits, misses) == (None, 0, 1) and len(lines) > 60
    # The statements' code keeps the events it ran under until it next runs without them: one more
    # check takes the statements, and the one after that the gate.
    assert driver._attention_unsigned_scalars_reason(*launch()) is None
    assert _counted(gate, driver._attention_unsigned_scalars_reason, *launch()) == (None, 1, 0)


def test_the_sweep_reaches_both_the_gate_and_the_statements(gate):
    answer, hits, misses = None, 0, 0
    before = gate.attention_scalar_statistics()
    for descriptor, kargs, signatures, payloads in cases():
        assert driver._attention_unsigned_scalars_reason(descriptor, kargs, signatures, payloads) == reference(
            descriptor, kargs, signatures, payloads
        )
    after = gate.attention_scalar_statistics()
    assert after["hits"] - before["hits"] > 50 and after["misses"] - before["misses"] > 500


def test_the_gate_declines_while_the_check_is_monitored(gate):
    import sys

    monitoring = sys.monitoring
    tool, code, lines = monitoring.DEBUGGER_ID, driver._attention_scalar_statements.__code__, []
    monitoring.use_tool_id(tool, "attention-scalar-gate-test")
    try:
        monitoring.register_callback(tool, monitoring.events.LINE, lambda code, line: lines.append(line))
        monitoring.set_local_events(tool, code, monitoring.events.LINE)
        answer, hits, misses = _counted(gate, driver._attention_unsigned_scalars_reason, *launch())
    finally:
        monitoring.set_local_events(tool, code, 0)
        monitoring.register_callback(tool, monitoring.events.LINE, None)
        monitoring.free_tool_id(tool)
    assert (answer, hits, misses) == (None, 0, 1) and len(lines) > 60
    # The statements' code keeps the events it ran under until it next runs without them: one more
    # check takes the statements, and the one after that the gate.
    assert driver._attention_unsigned_scalars_reason(*launch()) is None
    assert _counted(gate, driver._attention_unsigned_scalars_reason, *launch()) == (None, 1, 0)


def test_the_gate_declines_a_spec_the_import_statement_would_wait_on(gate, monkeypatch):
    import types

    with monkeypatch.context() as patch:
        patch.setattr(sig.__spec__, "_initializing", True)
        assert _counted(gate, driver._attention_unsigned_scalars_reason, *launch()) == (None, 0, 1)
    asked = []

    class Spec(types.SimpleNamespace):
        @property
        def _initializing(self):
            asked.append("_initializing")
            return False

    with monkeypatch.context() as patch:
        patch.setattr(sig, "__spec__", Spec(name=sig.__name__))
        assert _counted(gate, driver._attention_unsigned_scalars_reason, *launch()) == (None, 0, 1)
    assert asked == ["_initializing"]
    assert _counted(gate, driver._attention_unsigned_scalars_reason, *launch()) == (None, 1, 0)


# ---- Independent review, 2026-12-11: states the gate has to see ------------------------------------


def test_the_gate_declines_a_layout_changed_behind_its_proxy(gate):
    import gc

    (behind,) = gc.get_referents(sig.EXACT_INTEGER_LAYOUT)
    original = behind["i32"]
    for stand_in in (5, (4, True), (8, True)):  # not a layout; an equal layout that is another object; a wrong one
        behind["i32"] = stand_in
        try:
            expected = reference(*launch()) if stand_in != 5 else None
            answer, hits, misses = _counted(gate, driver._attention_unsigned_scalars_reason, *launch())
        finally:
            behind["i32"] = original
        assert (hits, misses) == (0, 1)
        if stand_in == 5:
            assert answer == "the scalar domain could not be evaluated (TypeError)"  # what the statements say of it
        else:
            assert answer == expected
    behind["i16"] = (2, True)
    try:
        assert _counted(gate, driver._attention_unsigned_scalars_reason, *launch()) == (None, 0, 1)
    finally:
        del behind["i16"]
    assert _counted(gate, driver._attention_unsigned_scalars_reason, *launch()) == (None, 1, 0)


def test_the_gate_declines_under_global_monitoring(gate):
    import sys

    monitoring = sys.monitoring
    tool, lines = monitoring.PROFILER_ID, []
    code = driver._attention_scalar_statements.__code__
    monitoring.use_tool_id(tool, "attention-scalar-gate-global")
    try:
        monitoring.register_callback(tool, monitoring.events.LINE, lambda where, line: lines.append(where))
        monitoring.set_events(tool, monitoring.events.LINE)
        answer, hits, misses = _counted(gate, driver._attention_unsigned_scalars_reason, *launch())
    finally:
        monitoring.set_events(tool, 0)
        monitoring.register_callback(tool, monitoring.events.LINE, None)
        monitoring.free_tool_id(tool)
    assert (answer, hits, misses) == (None, 0, 1) and lines.count(code) > 60
    # The statements' code keeps the events it ran under until it next runs without them: one more
    # check takes the statements, and the one after that the gate.
    assert driver._attention_unsigned_scalars_reason(*launch()) is None
    assert _counted(gate, driver._attention_unsigned_scalars_reason, *launch()) == (None, 1, 0)


class Peeking(Tensorish):
    """A tensor whose storage read looks at the frame that asked for it."""

    def __init__(self, seen):
        super().__init__(64)
        self.seen = seen

    def untyped_storage(self):
        import sys

        frame = sys._getframe(1)
        assert frame.f_code is driver._attention_unsigned_scalars_reason.__code__
        self.seen.append({name: type(value).__name__ for name, value in frame.f_locals.items()})
        return super().untyped_storage()


def test_the_storage_loop_sees_the_same_frame_with_and_without_the_gate(gate, monkeypatch):
    views = []
    for selected in (driver._ATTENTION_SCALAR_GATE, None):
        seen = []
        descriptor, kargs, signatures, payloads = launch()
        kargs.append(Peeking(seen))
        signatures.append("*fp32")
        payloads.append(None)
        with monkeypatch.context() as patch:
            patch.setattr(driver, "_ATTENTION_SCALAR_GATE", selected)
            answer, hits, misses = _counted(
                gate, driver._attention_unsigned_scalars_reason, descriptor, kargs, signatures, payloads
            )
        assert answer is None and (hits, misses) == ((1, 0) if selected is not None else (0, 0))
        views.append(seen)
    assert len(views[0]) == 1 and views[0] == views[1]


def test_a_copy_of_the_check_with_other_statements_runs_those_statements(gate):
    import types

    asked = []

    def statements(descriptor, kargs, signatures, scalar_payloads):
        asked.append(len(kargs))
        return "refused by the stand-in"

    copied = types.FunctionType(
        driver._attention_unsigned_scalars_reason.__code__,
        {**vars(driver), "_attention_scalar_statements": statements},
    )
    assert _counted(gate, copied, *launch()) == ("refused by the stand-in", 0, 1)
    assert asked == [14]

    counted = []

    def length(value):
        counted.append(type(value))
        return len(value)

    relinked = types.FunctionType(driver._attention_scalar_statements.__code__, {**vars(driver), "len": length})
    copied = types.FunctionType(
        driver._attention_unsigned_scalars_reason.__code__,
        {**vars(driver), "_attention_scalar_statements": relinked},
    )
    assert _counted(gate, copied, *launch()) == (None, 0, 1)
    assert counted


FRESH = r"""
import gc, json, sys, types
from triton_msl.backend import _launch_signature as sig
asked = []
case, when = sys.argv[1], sys.argv[2]


def replace():
    if case == "layout with its own get":
        class Layout(dict):
            def get(self, key, default=None):
                asked.append(key)
                return dict.get(self, key, default)
        sig.EXACT_INTEGER_LAYOUT = types.MappingProxyType(Layout(sig.EXACT_INTEGER_LAYOUT))
    elif case == "layout without u64":
        sig.EXACT_INTEGER_LAYOUT = types.MappingProxyType(
            {"i32": (4, True), "u32": (4, False), "i64": (8, True), "x": (8, False)}
        )
    elif case == "layout with a wide width":
        sig.EXACT_INTEGER_LAYOUT = types.MappingProxyType(
            {"i32": (2**70, True), "u32": (4, False), "i64": (8, True), "u64": (8, False)}
        )
    elif case == "layout that is not a proxy":
        class Layout(dict):
            def get(self, key, default=None):
                asked.append(key)
                return dict.get(self, key, default)
        sig.EXACT_INTEGER_LAYOUT = Layout(sig.EXACT_INTEGER_LAYOUT)
    elif case == "spec type with a descriptor":
        class Flag:
            def __get__(self, instance, owner):
                asked.append("_initializing")
                return False
            def __set__(self, instance, value):
                instance.__dict__["_initializing"] = value
        type(sig.__spec__)._initializing = Flag()
    elif case in ("statements replaced", "statements code replaced"):
        from triton_msl.backend import driver

        def mine(descriptor, kargs, signatures, scalar_payloads):
            asked.append(len(kargs))
            return "refused by the stand-in"

        if case == "statements replaced":
            # With the one name of the driver's that the statements read, as a caller could import it.
            globals()["_ATTENTION_SCALAR_TAGS"] = driver._ATTENTION_SCALAR_TAGS
            driver._attention_scalar_statements = mine
        else:
            driver._attention_scalar_statements.__code__ = mine.__code__
            driver._attention_scalar_statements.__globals__["asked"] = asked
    elif case not in ("ordinary", "import times"):
        raise SystemExit("unknown case " + case)


if when == "before the driver is imported":
    replace()
import test_attention_scalar_check_exact_integers as t
from triton_msl.backend import driver
if when == "before the first launch":
    replace()
answers = []
for _ in range(3):
    arguments = t.launch()
    expected = t.reference(*arguments)
    answers.append([driver._attention_unsigned_scalars_reason(*t.launch()), expected])
native = sig._binder_native
print(json.dumps({
    "answers": answers,
    "asked": asked,
    "selected": driver._ATTENTION_SCALAR_GATE is not None,
    "statistics": native.attention_scalar_statistics()
    if native is not None and hasattr(native, "attention_scalar_statistics") else None,
}))
"""


def _fresh(case, *options, when="before the first launch"):
    import json
    import os
    import subprocess
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join([here, *sys.path])
    done = subprocess.run(
        [sys.executable, "-B", *options, "-c", FRESH, case, when],
        capture_output=True,
        text=True,
        env=environment,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1]), done.stderr


def test_a_fresh_process_takes_the_gate(gate):
    record, _ = _fresh("ordinary")
    assert record["selected"] and record["statistics"] == {"hits": 3, "misses": 0}
    assert record["answers"] == [[None, None]] * 3


@pytest.mark.parametrize("when", ("before the driver is imported", "before the first launch"))
@pytest.mark.parametrize(
    "case, asked",
    [
        ("layout with its own get", ["i32"] * 42),
        ("layout that is not a proxy", ["i32"] * 42),
        ("layout without u64", []),
        ("layout with a wide width", []),
        ("spec type with a descriptor", None),
    ],
)
def test_a_state_replaced_early_is_seen_by_the_statements(gate, case, asked, when):
    record, _ = _fresh(case, when=when)
    assert all(answer == expected for answer, expected in record["answers"]), record
    if asked is None:
        # Once for every check's import statement (and for the other imports of that module).
        assert set(record["asked"]) == {"_initializing"} and len(record["asked"]) >= 3
    else:
        assert record["asked"] == asked
    assert record["statistics"]["hits"] == 0


@pytest.mark.parametrize("case", ("statements replaced", "statements code replaced"))
def test_statements_replaced_before_the_first_launch_are_the_ones_called(gate, case):
    record, _ = _fresh(case)
    assert [answer for answer, _ in record["answers"]] == ["refused by the stand-in"] * 3
    assert record["asked"] == [14] * 3 and record["statistics"]["hits"] == 0


def _answers_by_depth(check, depths):
    """The check's answer from ``depth`` frames further down, or the error that depth raises by itself."""
    import sys

    def dive(remaining):
        if remaining:
            return dive(remaining - 1)
        return check(*arguments)

    out = []
    for depth in depths:
        arguments = launch()  # built up here: building them needs as many frames as the check does
        try:
            out.append(dive(depth))
        except RecursionError:
            out.append("RecursionError before the check")
    return out


def test_the_gate_answers_as_the_statements_do_at_the_recursion_limit(gate, monkeypatch):
    import sys

    limit = sys.getrecursionlimit()
    frame, here = sys._getframe(), 0
    while frame is not None:
        frame, here = frame.f_back, here + 1
    depths = range(limit - here - 12, limit - here + 4)
    with_gate = _answers_by_depth(driver._attention_unsigned_scalars_reason, depths)
    with monkeypatch.context() as patch:
        patch.setattr(driver, "_ATTENTION_SCALAR_GATE", None)
        without = _answers_by_depth(driver._attention_unsigned_scalars_reason, depths)
    assert with_gate == without
    # The window crosses the limit: the check passes above it, refuses where its statements
    # cannot be called, and is not reached below that.
    assert without[0] is None and without[-1] == "RecursionError before the check"
    assert "the scalar domain could not be evaluated (RecursionError)" in without


HOOKED = r"""
import json, sys
try:
    import _testinternalcapi as internal
except ImportError:
    internal = None
if internal is None or not hasattr(internal, "set_eval_frame_record"):
    print(json.dumps({"skip": "this interpreter's test module has no frame-evaluation recorder"}))
    raise SystemExit(0)
import test_attention_scalar_check_exact_integers as t
from triton_msl.backend import _launch_signature as sig, driver
native = sig._binder_native
check = driver._attention_unsigned_scalars_reason
check(*t.launch())  # selects the gate
selected = driver._ATTENTION_SCALAR_GATE is not None
names = []
arguments = t.launch()
internal.set_eval_frame_record(names)
try:
    hooked = t._counted(native, check, *arguments)
finally:
    internal.set_eval_frame_default()
print(json.dumps({
    "selected": selected,
    "hooked": hooked,
    "statements ran": "_attention_scalar_statements" in names,
    "afterwards": t._counted(native, check, *t.launch()),
}))
"""


def test_the_gate_declines_under_a_frame_evaluation_hook(gate):
    # In a child: the recorder lives in a CPython test extension, and loading an extension
    # changes the identity every later kernel in this process is cached under.
    import json
    import os
    import subprocess
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join([here, *sys.path])
    done = subprocess.run(
        [sys.executable, "-B", "-c", HOOKED], capture_output=True, text=True, env=environment, timeout=300
    )
    assert done.returncode == 0, done.stderr[-2000:]
    record = json.loads(done.stdout.strip().splitlines()[-1])
    if "skip" in record:
        pytest.skip(record["skip"])
    assert record["selected"]
    assert record["hooked"] == [None, 0, 1]
    assert record["statements ran"]
    assert record["afterwards"] == [None, 1, 0]


def test_the_gate_declines_while_its_caller_is_monitored(gate):
    import sys

    monitoring = sys.monitoring
    tool, code, called = monitoring.OPTIMIZER_ID, driver._attention_unsigned_scalars_reason.__code__, []
    monitoring.use_tool_id(tool, "attention-scalar-gate-caller")
    try:
        monitoring.register_callback(
            tool, monitoring.events.CALL, lambda where, offset, callee, argument: called.append(callee)
        )
        monitoring.set_local_events(tool, code, monitoring.events.CALL)
        answer, hits, misses = _counted(gate, driver._attention_unsigned_scalars_reason, *launch())
    finally:
        monitoring.set_local_events(tool, code, 0)
        monitoring.register_callback(tool, monitoring.events.CALL, None)
        monitoring.free_tool_id(tool)
    assert (answer, hits, misses) == (None, 0, 1)
    assert driver._attention_scalar_statements in called  # the call the gate would have hidden
    assert driver._attention_unsigned_scalars_reason(*launch()) is None
    assert _counted(gate, driver._attention_unsigned_scalars_reason, *launch()) == (None, 1, 0)


def test_the_import_time_report_keeps_its_line_for_every_check(gate):
    record, errors = _fresh("import times", "-X", "importtime=2")
    line = "import time: cached    | cached     | triton_msl.backend._launch_signature"
    assert record["answers"] == [[None, None]] * 3
    without_gate = [
        text for text in errors.splitlines() if "triton_msl.backend._launch_signature" in text and "cached" in text
    ]
    assert record["statistics"]["hits"] == 0 and len(without_gate) >= 3, (record, without_gate[:3], line)
