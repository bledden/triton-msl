"""A matmul storage plan rides in the packed launch descriptor as text.

The plan names which arguments hold the extents and strides and the block arithmetic; it is
the same on every launch of a kernel. As nested lists it was walked node by node on every
call and copied. As its canonical encoding it is one immutable string: the launch proves it
unchanged with one comparison, and the launcher reads the plan from tuples built once from
that text. What the producer records and what a kernel on disk holds are unchanged. CPU
witnesses of the boundary, not GPU arithmetic.
"""

import json
from types import SimpleNamespace

import pytest

from triton_msl.backend import _launch_contract as lc
from triton_msl.errors import MetalNonRecoverableError

from test_packed_launch_contract import FIELDS, _stamp, controlled_dependencies  # noqa: F401

REF = ["arg", 3, "i32"]
PLAN = [
    "matmul_grid_storage_v1",
    16,
    [0, 1, 2],
    [["arg", 3, "i32"], ["arg", 4, "i32"], None],
    [["arg", 6, "i32"], ["literal", 1, "i32"], ["arg", 7, "i32"], ["literal", 1, "i32"], ["arg", 8, "i32"], ["literal", 1, "i32"]],
    [[32, 32, 16], [1, 1, 1], [0, 0, 0]],
    [32, 32, "rows", [False, False], [REF, REF], [REF, REF], True],
]
OTHER = [PLAN[0], 32, *PLAN[2:]]


def _metadata(plan):
    data = dict(zip(FIELDS, (4, 1, 0, 128, [1], True, None, None, None, None, plan, None)))
    data.update(name="static_plan", execution_contract=_stamp())
    data["launch_contract"] = json.dumps(
        {
            "schema": 2,
            "kind": "metal-packed-launch",
            "name": data["name"],
            "execution_contract": data["execution_contract"],
            "fields": {f: data[f] for f in FIELDS},
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return SimpleNamespace(**data)


def _products(plan=PLAN):
    metadata = _metadata(plan)
    expected, _ = lc.validate_launch_products(metadata)
    return lc.pack_launch_metadata(metadata), expected


def _launch(packed, expected, plan=PLAN):
    """What the launcher does: the plan read once at construction, the snapshot of this call."""
    produced = lc.produced_static_plan(_metadata(plan))
    return lc.restore_static_plan(lc.validate_packed_launch(packed, expected), produced)


def _lists(value):
    return [_lists(child) for child in value] if type(value) is tuple else value


WIRE = lc._STATIC_PLAN_PREFIX + json.dumps(PLAN, sort_keys=True, separators=(",", ":"))


def test_the_plan_is_packed_as_its_canonical_text_and_the_producer_record_is_unchanged():
    packed, expected = _products()
    assert type(packed[10]) is str and packed[10] == WIRE
    assert json.loads(expected)[10] == WIRE
    # The record the compiler stamped (and a cached kernel holds) still carries the lists.
    assert json.loads(_metadata(PLAN).launch_contract)["fields"]["batched_dot_bounds"] == PLAN


@pytest.mark.parametrize("tag", lc._STATIC_PLAN_TAGS)
def test_the_launcher_reads_the_plan_as_tuples_equal_to_the_producers(tag):
    plan = [tag, *PLAN[1:]]
    snapshot = _launch(*_products(plan), plan)
    assert type(snapshot) is tuple and len(snapshot) == len(FIELDS)
    assert _lists(tuple(snapshot[10])) == plan

    def all_tuples(value):
        return type(value) is not list and (type(value) is not tuple or all(all_tuples(c) for c in value))

    # A list of this launch's own around values nothing can change.
    assert type(snapshot[10]) is list and all(all_tuples(child) for child in snapshot[10])
    with pytest.raises(TypeError):
        snapshot[10][4][0][1] = -999


def test_every_launch_gets_a_slot_of_its_own_around_the_same_immutable_values():
    packed, expected = _products()
    first, second = _launch(packed, expected), _launch(packed, expected)
    # The generic route admits a launch on the identity of the slot it validated in this call:
    # an earlier call's slot is a different object, as it was when the plan was lists.
    assert first[10] is not second[10] and first[10] == second[10]
    assert all(a is b for a, b in zip(first[10], second[10]) if type(a) is tuple)
    first[10][1] = 99
    assert _launch(packed, expected)[10][1] == 16
    assert first[4] == second[4] == [1] and first[4] is not second[4]


@pytest.mark.parametrize(
    "text",
    [
        "static-plan-v1:" + json.dumps(PLAN, sort_keys=True, separators=(",", ":")),
        "static-plan-v1:" + json.dumps(OTHER, sort_keys=True, separators=(",", ":")),
        "static-plan-v1:[",
        "not a plan",
        "",
    ],
)
def test_text_a_producer_record_already_holds_is_never_read_as_a_plan(text):
    """Found in review: only text this module made from a producer's lists stands for a plan.
    A record with a string in the slot keeps it a string, and the launcher refuses a malformed
    slot where it always did (after its enter hook), not earlier and not never."""
    assert lc.produced_static_plan(_metadata(text)) is None
    packed, expected = _products(text)
    assert packed[10] == text
    snapshot = _launch(packed, expected, text)
    assert type(snapshot[10]) is str and snapshot[10] == text
    # The same text beside a launcher that did produce a plan is still a changed descriptor.
    good_packed, good_expected = _products()
    if text != WIRE:
        with pytest.raises(MetalNonRecoverableError, match="packed launch contract"):
            _launch(_with(good_packed, text), good_expected)


@pytest.mark.parametrize(
    "plan",
    [
        None,
        ["attention_unsigned_scalars_v1", [3, 4], [], None],
        ["cpp_dense_dot_v1", 0, 1, 2, "pipeline", PLAN],
        ["matmul_grid_storage_v1", 16, {"not": "plain"}],
        ["matmul_grid_storage_v1", 16, 0.5],
        ["matmul_grid_storage_v9", *PLAN[1:]],
    ],
    ids=["none", "attention", "wrapped", "dict", "float", "unknown-tag"],
)
def test_any_other_plan_keeps_its_lists(plan):
    assert lc._static_plan_slot(plan) is plan
    packed, expected = _products(plan)
    assert packed[10] == plan
    assert lc.produced_static_plan(_metadata(plan)) is None
    assert _launch(packed, expected, plan)[10] == plan


def _with(packed, value):
    return packed[:10] + (value,) + packed[11:]


class _Text(str):
    pass


@pytest.mark.parametrize(
    "value",
    [
        None,
        PLAN,  # the lists the text stands for
        tuple(PLAN),
        WIRE[:-1],
        WIRE + " ",
        WIRE.replace("16", "32", 1),
        lc._STATIC_PLAN_PREFIX + json.dumps(OTHER, sort_keys=True, separators=(",", ":")),
        lc._STATIC_PLAN_PREFIX + json.dumps(PLAN),  # the same plan, not canonically spelled
        WIRE.encode(),
        [WIRE],
        0,
        False,
    ],
    ids=["none", "lists", "tuple", "truncated", "padded", "edited", "other-plan", "noncanonical", "bytes", "boxed", "zero", "false"],
)
def test_a_changed_plan_slot_refuses(value):
    packed, expected = _products()
    with pytest.raises(MetalNonRecoverableError, match="packed launch contract"):
        _launch(_with(packed, value), expected)
    # And the unchanged descriptor still launches afterwards.
    assert _lists(tuple(_launch(packed, expected)[10])) == PLAN


def test_an_equal_string_of_another_class_yields_the_expected_text_not_itself():
    packed, expected = _products()
    impostor = _Text(WIRE)
    snapshot = lc.validate_packed_launch(_with(packed, impostor), expected)
    assert type(snapshot[10]) is str and snapshot[10] is not impostor
    assert _lists(tuple(_launch(_with(packed, impostor), expected)[10])) == PLAN


@pytest.mark.parametrize(
    "body",
    [
        json.dumps(PLAN),  # spaces: not the canonical spelling
        json.dumps(["matmul_grid_storage_v9", 16], separators=(",", ":")),
        json.dumps(["matmul_grid_storage_v1", {"a": 1}], separators=(",", ":")),
        json.dumps(["matmul_grid_storage_v1", 0.5], separators=(",", ":")),
        json.dumps({"matmul_grid_storage_v1": 1}, separators=(",", ":")),
        "[",
        "",
    ],
)
def test_a_body_that_is_not_a_canonical_plain_plan_refuses(body):
    lc._static_plan.cache_clear()
    with pytest.raises(MetalNonRecoverableError, match="storage plan"):
        lc._static_plan(lc._STATIC_PLAN_PREFIX + body)


def test_a_decoder_replaced_alone_cannot_substitute_a_plan(monkeypatch):
    """The plan is read once, at construction, and must re-encode to its text. (A process whose
    decoder and encoder are both replaced is past what any check here can see, as it was for
    the snapshot the unchanged validator decodes on every call.)"""
    packed, expected = _products()
    lc._static_plan.cache_clear()
    real = json.loads
    swap = lambda text, *a, **k: OTHER if text == WIRE.split(":", 1)[1] else real(text, *a, **k)  # noqa: E731
    monkeypatch.setattr(lc.json, "loads", swap)
    with pytest.raises(MetalNonRecoverableError, match="canonical encoding"):
        lc.produced_static_plan(_metadata(PLAN))
    monkeypatch.setattr(lc.json, "loads", real)
    produced = lc.produced_static_plan(_metadata(PLAN))
    # After construction no decoder runs for the plan again.
    monkeypatch.setattr(lc.json, "loads", swap)
    snapshot = lc.restore_static_plan(lc.validate_packed_launch(packed, expected), produced)
    assert _lists(tuple(snapshot[10])) == PLAN


def test_a_hook_that_edits_what_it_was_given_changes_no_later_launch():
    packed, expected = _products()
    snapshot = _launch(packed, expected)
    snapshot[4].append(7)  # the fresh lists of this launch
    snapshot[10].append("extra")
    with pytest.raises(TypeError):
        snapshot[10][5][0][0] = 0
    again = _launch(packed, expected)
    assert again[4] == [1] and _lists(tuple(again[10])) == PLAN


def test_a_launcher_without_a_produced_plan_leaves_the_text_for_the_refusal():
    packed, expected = _products()
    snapshot = lc.restore_static_plan(lc.validate_packed_launch(packed, expected), None)
    assert type(snapshot[10]) is str


def test_two_kernels_with_different_plans_do_not_share_one():
    a, b = _launch(*_products(PLAN)), _launch(*_products(OTHER), OTHER)
    assert _lists(tuple(a[10])) == PLAN and _lists(tuple(b[10])) == OTHER
    packed_a, _ = _products(PLAN)
    _, expected_b = _products(OTHER)
    with pytest.raises(MetalNonRecoverableError, match="packed launch contract"):
        _launch(packed_a, expected_b)


def _large():
    """A record with a whole shader in it takes the checked-copy path, not the JSON one."""
    packed = (4, 1, 0, 128, [1], True, None, None, None, ["template", "shader text\n" * 128, 0], WIRE, None)
    expected = json.dumps(packed, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert lc._packed_snapshot_plan(expected) is not None
    return packed, expected


def test_the_checked_copy_returns_the_expected_text_and_the_same_plan():
    packed, expected = _large()
    snapshot = lc.validate_packed_launch(packed, expected)
    assert type(snapshot[10]) is str and snapshot[10] == WIRE
    first, second = _launch(packed, expected), _launch(packed, expected)
    assert first[10] is not second[10] and _lists(tuple(first[10])) == PLAN
    assert first[9] == second[9] and first[9] is not second[9]


@pytest.mark.parametrize(
    "value",
    [None, PLAN, WIRE[:-1], WIRE.replace("16", "32", 1), WIRE.encode(), [WIRE], 0],
    ids=["none", "lists", "truncated", "edited", "bytes", "boxed", "zero"],
)
def test_the_checked_copy_refuses_a_changed_plan_slot(value):
    packed, expected = _large()
    with pytest.raises(MetalNonRecoverableError, match="packed launch contract"):
        _launch(_with(packed, value), expected)


def test_the_checked_copy_takes_the_expected_text_for_an_equal_string_of_another_class():
    packed, expected = _large()
    impostor = _Text(WIRE)
    snapshot = lc.validate_packed_launch(_with(packed, impostor), expected)
    assert type(snapshot[10]) is str and snapshot[10] is not impostor
