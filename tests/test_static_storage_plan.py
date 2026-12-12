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


def _launch(packed, expected):
    return lc.restore_static_plan(lc.validate_packed_launch(packed, expected))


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
    snapshot = _launch(*_products(plan))
    assert type(snapshot) is tuple and len(snapshot) == len(FIELDS)
    assert _lists(snapshot[10]) == plan

    def all_tuples(value):
        return type(value) is not list and (type(value) is not tuple or all(all_tuples(c) for c in value))

    assert type(snapshot[10]) is tuple and all_tuples(snapshot[10])
    with pytest.raises(TypeError):
        snapshot[10][4][0][1] = -999


def test_every_launch_gets_the_same_immutable_plan_and_fresh_containers_around_it():
    packed, expected = _products()
    first, second = _launch(packed, expected), _launch(packed, expected)
    assert first[10] is second[10]
    assert first[4] == second[4] == [1] and first[4] is not second[4]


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
    assert _launch(packed, expected)[10] == plan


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
    assert _lists(_launch(packed, expected)[10]) == PLAN


def test_an_equal_string_of_another_class_yields_the_expected_text_not_itself():
    packed, expected = _products()
    impostor = _Text(WIRE)
    snapshot = lc.validate_packed_launch(_with(packed, impostor), expected)
    assert type(snapshot[10]) is str and snapshot[10] is not impostor
    assert _lists(lc.restore_static_plan(snapshot)[10]) == PLAN


@pytest.mark.parametrize(
    "wire",
    [
        "static-plan-v0:" + WIRE.split(":", 1)[1],
        "x" + WIRE,
        WIRE.split(":", 1)[1],
        "",
    ],
)
def test_text_that_is_not_a_static_plan_refuses(wire):
    snapshot = _launch(*_products())
    with pytest.raises(MetalNonRecoverableError, match="storage plan"):
        lc.restore_static_plan(snapshot[:10] + (wire,) + snapshot[11:])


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


def test_a_replaced_decoder_cannot_substitute_a_plan(monkeypatch):
    packed, expected = _products()
    lc._static_plan.cache_clear()
    real = json.loads
    monkeypatch.setattr(lc.json, "loads", lambda text, *a, **k: OTHER if text == WIRE.split(":", 1)[1] else real(text, *a, **k))
    # Before the first decode: the substituted plan does not re-encode to the text.
    with pytest.raises(MetalNonRecoverableError, match="canonical encoding"):
        _launch(packed, expected)
    monkeypatch.setattr(lc.json, "loads", real)
    plan = _launch(packed, expected)[10]
    # After it: the tuples are already built, and no decoder runs for the plan again.
    monkeypatch.setattr(lc.json, "loads", lambda text, *a, **k: OTHER if text == WIRE.split(":", 1)[1] else real(text, *a, **k))
    assert _launch(packed, expected)[10] is plan and _lists(plan) == PLAN


def test_a_hook_that_edits_what_it_was_given_changes_no_later_launch():
    packed, expected = _products()
    snapshot = _launch(packed, expected)
    snapshot[4].append(7)  # the fresh list of this launch
    with pytest.raises(TypeError):
        snapshot[10][5][0][0] = 0
    again = _launch(packed, expected)
    assert again[4] == [1] and _lists(again[10]) == PLAN


def test_two_kernels_with_different_plans_do_not_share_one():
    a, b = _launch(*_products(PLAN)), _launch(*_products(OTHER))
    assert _lists(a[10]) == PLAN and _lists(b[10]) == OTHER and a[10] is not b[10]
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
    assert first[10] is second[10] and _lists(first[10]) == PLAN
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
