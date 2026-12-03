"""Backward attention kernels that store whole tiles, a delta stored through a column view,
and a K read once per orientation.

Three spellings of trifast's backward kernels that the reporter's fork uses and the backward
makers had refused:

* an output store with no boundary mask (the fork's ``PADDED`` branch). The source then
  writes every row or key of its tile, the ones past ``N`` included, with what it computes
  there: each masked load's zero and the sentinel's score. On tensors longer than ``N`` those
  cells are results like any other;
* ``tl.store(d_ptrs[:, None], delta[:, None])``, the delta stored as an [n, 1] tile;
* K loaded twice in one iteration, as K(d, k) for the score dot and as K(k, d) for the dQ
  dot, each load scaled.

Each is launched on trifast's kernels (copied in tests/test_fa_bwd_routing.py) with strided
tensors larger than the logical shape in every axis, into poisoned outputs, and compared with
a float64 evaluation of the source. Every near miss of a proof step refuses.
"""

import pytest
import torch
import triton

import tests.test_fa_bwd_address_witness as witness
import tests.test_what_a_masked_backward_load_supplies as supplies
from tests.test_fa_bwd_address_witness import CANON, DIM, HC, INST, N, POISON, fa_hits  # noqa: F401
from triton_msl.errors import MetalNonRecoverableError

requires_mps = pytest.mark.skipif(
    not (torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")),
    reason="needs MPS + compile_shader",
)

BLOCK = 32
TILED = triton.cdiv(N, BLOCK) * BLOCK  # the rows and keys the programs' tiles cover
assert N < TILED, "the last tile has to reach past N"

# Each output store of the three kernels, and the same store without its boundary mask.
STORES = {
    "dk": (
        "tl.store(dk_ptrs, dk_block.to(input_dtype), mask_k[:, None])",
        "tl.store(dk_ptrs, dk_block.to(input_dtype))",
    ),
    "dv": (
        "tl.store(dv_ptrs, dv_block.to(input_dtype), mask_k[:, None])",
        "tl.store(dv_ptrs, dv_block.to(input_dtype))",
    ),
    "delta": ("tl.store(d_ptrs, delta.to(input_dtype), mask=mask_j)", "tl.store(d_ptrs, delta.to(input_dtype))"),
    "dq": (
        "tl.store(dq_ptrs, dq_block.to(input_dtype), mask=mask_j[:, None])",
        "tl.store(dq_ptrs, dq_block.to(input_dtype))",
    ),
    "db": (
        "tl.store(db_ptrs, db_block.to(input_dtype), mask=mask_j[:, None] & mask_k[None, :])",
        "tl.store(db_ptrs, db_block.to(input_dtype))",
    ),
}
COLUMN = "tl.store(d_ptrs[:, None], delta.to(input_dtype)[:, None])"
COLUMN_MASKED = "tl.store(d_ptrs[:, None], delta.to(input_dtype)[:, None], mask=mask_j[:, None])"
WHOLE_CASES = [
    ("kv", ("dk", "dv")),
    ("kv", ("dk",)),
    ("kv", ("dv",)),
    ("q", ("dq", "delta")),
    ("q", ("dq",)),
    ("q", ("delta",)),
    ("b", ("db",)),
]


def _whole(roles):
    return [STORES[role] for role in roles]


def _expected(kind, t, whole):
    """The source's result: its sums below N, and zero in every cell past N of a tile it stores
    whole. With this module's sentinel (-1e9) and finite tensors every probability past N is
    zero, so every sum there is."""
    out = dict(zip(witness.OUTPUTS[kind], witness._expected(kind, {}, t)))
    strides = {name: x.stride() for name, x in t.items()}
    rows, d = torch.arange(TILED)[:, None], torch.arange(DIM)[None, :]
    past = rows[N:]
    for role in whole:
        flat = out[role].view(-1)
        for h in range(HC):
            if role == "db":
                cells = CANON["db"](strides["db"], h, rows, rows.T)
                flat[cells[(rows >= N) | (rows.T >= N)]] = 0.0
                continue
            for i in range(INST):
                cells = (
                    CANON["delta"](strides["delta"], h, i, past)
                    if role == "delta"
                    else CANON[role](strides[role], h, i, past, d)
                )
                flat[cells.reshape(-1)] = 0.0
    return [out[name] for name in witness.OUTPUTS[kind]]


def _check(kind, fn, whole, hits):
    t = witness._inputs(kind, seed=1701)
    outputs = witness._launch(kind, fn, t)
    assert hits == [True]
    for name, got, expected in zip(witness.OUTPUTS[kind], outputs, _expected(kind, t, whole)):
        got = got.cpu().double()
        written = expected != POISON
        assert torch.equal(got != POISON, written), f"{name}: {int(((got != POISON) != written).sum())} cells differ"
        scale = max(1.0, float(expected[written].abs().max()))
        torch.testing.assert_close(got[written], expected[written], atol=2e-4 * scale, rtol=2e-3)


@requires_mps
@pytest.mark.parametrize("kind,whole", WHOLE_CASES, ids=[f"{k}-{'+'.join(w)}" for k, w in WHOLE_CASES])
def test_a_store_without_its_mask_writes_the_whole_tile(kind, whole, fa_hits):
    _check(kind, witness._variant(witness.KERNELS[kind], *_whole(whole)), whole, fa_hits)


@requires_mps
@pytest.mark.parametrize(
    "store,whole",
    [(COLUMN, ("delta",)), (COLUMN_MASKED, ())],
    ids=["whole", "masked"],
)
def test_delta_stored_through_a_column_view(store, whole, fa_hits):
    fn = witness._variant(witness.KERNELS["q"], (STORES["delta"][0], store))
    _check("q", fn, whole, fa_hits)


# K read a second time, as K(d, k) rebuilt from the base pointer, for the score dot. The
# kernel's own load stays K(k, d) on its carried pointer and feeds the dQ dot.
SCORES = 'scores = tl.dot(q_block, tl.trans(k_block), b_block, input_precision="ieee")'
AGAIN_PTRS = "base_k_ptr + (d_idxs[:, None] * stride_kd) + ((k_idxs + start_k)[None, :] * stride_kn)"
AGAIN_LOAD = f"kt_block = tl.load({AGAIN_PTRS}, mask_k[None, :])"
AGAIN_SCALE = "kt_block = kt_block * tl.full([1], value=sm_scale, dtype=input_dtype)"
AGAIN_DOT = 'scores = tl.dot(q_block, kt_block, b_block, input_precision="ieee")'


def _again(load=AGAIN_LOAD, scale=AGAIN_SCALE, between=""):
    lines = [between, load, scale, AGAIN_DOT]
    return (SCORES, "\n        ".join(line for line in lines if line))


@requires_mps
@pytest.mark.parametrize("whole", [(), ("dq", "delta")], ids=["masked", "whole"])
def test_k_read_once_per_orientation_is_one_tile(whole, fa_hits):
    fn = witness._variant(witness.KERNELS["q"], _again(), *_whole(whole))
    _check("q", fn, whole, fa_hits)


@requires_mps
def test_the_fork_s_three_spellings_together(fa_hits):
    """The fork's ``_bwd_q`` with ``PADDED=True``: both K loads, the column delta, whole tiles."""
    fn = witness._variant(witness.KERNELS["q"], _again(), (STORES["delta"][0], COLUMN), STORES["dq"])
    _check("q", fn, ("dq", "delta"), fa_hits)


# The kernel's own K(k, d) lines, which feed the dQ dot.
OWN_PTRS = "k_ptrs = base_k_ptr + (k_idxs[:, None] * stride_kn) + (d_idxs[None, :] * stride_kd)"
OWN_LOAD = "k_block = tl.load(k_ptrs, mask_k[:, None])"
OWN_SCALE = "k_block = k_block * tl.full([1], value=sm_scale, dtype=input_dtype)"


def _own(old, new):
    """Both K loads, with one of the kernel's own K lines changed."""
    return [_again(), (old, new)]


NEAR_MISSES = {
    # The K of the dQ dot is another tile than the score dot's, or the same one through
    # other arithmetic.
    "dq_key_plus_1": (_own(OWN_PTRS, OWN_PTRS.replace("(k_idxs[", "((k_idxs + 1)[")), "biased-FA backward: K:"),
    "dq_another_tensor": (_own(OWN_PTRS, OWN_PTRS.replace("base_k_ptr", "base_q_ptr")), ""),
    "dq_not_scaled": (_own(OWN_SCALE, ""), "could not be resolved"),
    "dq_scaled_twice": (_own(OWN_SCALE, OWN_SCALE + "\n        " + OWN_SCALE), "could not be resolved"),
    "dq_scaled_by_a_literal": (_own(OWN_SCALE, "k_block = k_block * 0.25"), "could not be resolved"),
    "dq_scaled_by_the_sentinel": (_own(OWN_SCALE, OWN_SCALE.replace("sm_scale", "neg_inf")), "could not be resolved"),
    "dq_no_mask": (_own(OWN_LOAD, "k_block = tl.load(k_ptrs)"), "could not be resolved"),
    "dq_the_row_mask": (
        _own(OWN_LOAD, OWN_LOAD.replace("mask_k[:, None]", "mask_j[:, None]")),
        "could not be resolved",
    ),
    "dq_another_other": (
        _own(OWN_LOAD, OWN_LOAD.replace("mask_k[:, None])", "mask_k[:, None], other=1.0)")),
        "could not be resolved",
    ),
    # The same changes on the load the score dot reads.
    "key_plus_1": (
        _again(load=AGAIN_LOAD.replace("(k_idxs + start_k)", "(k_idxs + start_k + 1)")),
        "biased-FA backward: K:",
    ),
    "depth_reversed": (
        _again(load=AGAIN_LOAD.replace("d_idxs[:, None]", "(DIM - 1 - d_idxs)[:, None]")),
        "biased-FA backward:",
    ),
    "another_tensor": (_again(load=AGAIN_LOAD.replace("base_k_ptr", "base_v_ptr")), "could not be resolved"),
    "not_scaled": (_again(scale=""), "could not be resolved"),
    "scaled_twice": (_again(scale=AGAIN_SCALE + "\n        " + AGAIN_SCALE), "could not be resolved"),
    "scaled_by_a_literal": (_again(scale="kt_block = kt_block * 0.25"), "could not be resolved"),
    "scaled_by_the_sentinel": (_again(scale=AGAIN_SCALE.replace("sm_scale", "neg_inf")), "could not be resolved"),
    "no_mask": (_again(load=f"kt_block = tl.load({AGAIN_PTRS})"), "could not be resolved"),
    "the_row_mask": (_again(load=AGAIN_LOAD.replace("mask_k[None, :]", "mask_j[None, :]")), "could not be resolved"),
    "another_other": (
        _again(load=AGAIN_LOAD.replace("mask_k[None, :])", "mask_k[None, :], other=1.0)")),
        "could not be resolved",
    ),
}
# The kernel's own delta store, moved between the two K loads of each iteration: the same two
# stores, and K read on either side of one of them.
DELTA_BETWEEN = [("\n    " + STORES["delta"][0] + "\n", "\n"), _again(between=STORES["delta"][0])]


@requires_mps
@pytest.mark.parametrize("name", sorted(NEAR_MISSES))
def test_a_second_k_load_that_is_not_the_first_refuses(name, fa_hits):
    edits, fragment = NEAR_MISSES[name]
    fn = witness._variant(witness.KERNELS["q"], *(edits if isinstance(edits, list) else [edits]))
    with pytest.raises(MetalNonRecoverableError) as refusal:
        witness._launch("q", fn, witness._inputs("q", seed=1702))
    assert fragment in str(refusal.value)
    assert fa_hits == []


@requires_mps
def test_a_store_between_the_two_k_loads_refuses(fa_hits):
    fn = witness._variant(witness.KERNELS["q"], *DELTA_BETWEEN)
    with pytest.raises(MetalNonRecoverableError):
        witness._launch("q", fn, witness._inputs("q", seed=1706))
    assert fa_hits == []


@requires_mps
@pytest.mark.parametrize("axis", ["d_ptrs[None, :], delta.to(input_dtype)[None, :]"], ids=["row_view"])
def test_another_view_of_the_delta_store_refuses(axis, fa_hits):
    fn = witness._variant(witness.KERNELS["q"], (STORES["delta"][0], f"tl.store({axis})"))
    with pytest.raises(MetalNonRecoverableError):
        witness._launch("q", fn, witness._inputs("q", seed=1704))
    assert fa_hits == []


# A load's `other` that is not zero, next to a whole-tile store. Past N the makers hold zero
# wherever only that store can see it, so these stay refused whichever load carries it.
OTHER_ROLES = {
    "kv": ("q", "k", "v", "b", "lse", "do", "delta"),
    "q": ("q", "k", "v", "b", "lse", "do", "o"),
    "b": ("q", "k", "v", "b", "lse", "do", "delta"),
}


@requires_mps
@pytest.mark.parametrize(
    "kind,role",
    [(kind, role) for kind, roles in OTHER_ROLES.items() for role in roles],
)
def test_a_whole_tile_store_with_an_other_that_is_not_zero_refuses(kind, role):
    whole = {"kv": ("dk", "dv"), "q": ("dq", "delta"), "b": ("db",)}[kind]
    fn = supplies._kernel(kind, {role: 0.5}, *_whole(whole))
    with pytest.raises(MetalNonRecoverableError, match="every masked load supplying zero"):
        witness._launch(kind, fn, witness._inputs(kind, seed=1705))


@requires_mps
@pytest.mark.parametrize("kind", ["kv", "q", "b"])
def test_an_explicit_zero_other_is_the_load_s_own_zero(kind, fa_hits):
    whole = {"kv": ("dk", "dv"), "q": ("dq", "delta"), "b": ("db",)}[kind]
    fn = supplies._kernel(kind, {}, *_whole(whole))  # every load spelled with other=0
    _check(kind, fn, whole, fa_hits)


# ---------------------------------------------------------------------------------------
# What the cells past N hold with a sentinel whose probability is not zero, a NaN, an infinity
# ---------------------------------------------------------------------------------------

SENTINELS = [-1e9, -supplies.INF, 0.0, 5.0, 80.0, 1e9, supplies.INF, supplies.NAN]


def _run_whole(kind, sentinel, n, dim, dtype, edit_inputs=None, seed=2101):
    whole = supplies.OUTPUTS[kind]
    t = supplies._inputs(kind, n, dim, dtype, seed)
    assert t["q"].shape[2] == triton.cdiv(n, BLOCK) * BLOCK, "the tensors end where the last tile ends"
    if edit_inputs:
        edit_inputs(t)
    fn = supplies._kernel(kind, {}, *_whole(whole))
    outputs = supplies._launch(kind, fn, t, n, dim, sentinel)
    expected = supplies._source(kind, t, {}, sentinel, n, dim, dtype, whole=whole)
    for want in expected:
        assert bool((want != POISON).all()), "every cell of the tensors is a cell of a tile"
    supplies._same(outputs, expected, supplies.TOLERANCE[dtype])
    return outputs, t


@requires_mps
@pytest.mark.parametrize("sentinel", SENTINELS, ids=[supplies._spell(s) for s in SENTINELS])
@pytest.mark.parametrize("n", [48, 80])
@pytest.mark.parametrize("dim,dtype,maker", supplies.SHAPES["kv"], ids=supplies.SHAPE_IDS["kv"])
def test_whole_dk_dv_tiles_hold_the_source_s_values_past_n(dim, dtype, maker, n, sentinel):
    _run_whole("kv", sentinel, n, dim, dtype)


@requires_mps
@pytest.mark.parametrize("sentinel", SENTINELS, ids=[supplies._spell(s) for s in SENTINELS])
@pytest.mark.parametrize("n", [48, 80])
@pytest.mark.parametrize("dim,dtype,maker", supplies.SHAPES["q"], ids=supplies.SHAPE_IDS["q"])
def test_whole_dq_delta_tiles_hold_the_source_s_values_past_n(dim, dtype, maker, n, sentinel):
    _run_whole("q", sentinel, n, dim, dtype)


def _one_value(name, value):
    def edit(t):
        t[name][0, 0, 3, 5] = value

    return edit


@requires_mps
@pytest.mark.parametrize("value", [supplies.NAN, supplies.INF, -supplies.INF], ids=["nan", "inf", "minus_inf"])
@pytest.mark.parametrize("name", ["v", "k", "do", "q"])
@pytest.mark.parametrize("kind,dim", [("kv", 32), ("kv", 64), ("q", 32), ("q", 64)])
def test_a_value_that_is_not_finite_reaches_the_cells_past_n_as_in_the_source(kind, dim, name, value):
    """A row past N multiplies its zero by every key's value: 0 * inf and 0 * NaN are NaN there
    too, and only an unmasked store shows it."""
    _run_whole(kind, 5.0, 48, dim, torch.float32, _one_value(name, value), seed=2102)


# ---------------------------------------------------------------------------------------
# dbias, whole tiles: every cell with a row or a key past N is a sum over the instances too
# ---------------------------------------------------------------------------------------


def _dbias_source(t, sentinel):
    """The source's dbias on whole tiles, one head at a time, in float64 with the sentinel and
    the exponent rounded to fp32 where the source holds them."""
    f = lambda x: x.float().double()
    strides = {name: x.stride() for name, x in t.items()}
    sm = f(torch.tensor(witness.SM, dtype=torch.float64))
    snt = f(torch.tensor(float(sentinel), dtype=torch.float64))
    rows, d = torch.arange(TILED)[:, None], torch.arange(DIM)[None, :]
    keep = (rows < N).reshape(-1)
    inside = keep[:, None] & keep[None, :]
    zero = torch.tensor(0.0, dtype=torch.float64)
    clamped = rows.clamp(max=N - 1)
    out = torch.full(t["db"].shape, POISON, dtype=torch.float64)

    def tile(name, *index):
        return witness._gather(t[name], CANON[name](strides[name], *index))

    for h in range(HC):
        db = torch.zeros(TILED, TILED, dtype=torch.float64)
        bias = torch.where(inside, tile("b", h, 0, clamped, clamped.T), zero)
        for i in range(N):
            q = torch.where(keep[:, None], tile("q", h, i, clamped, d), zero)
            k = torch.where(keep[:, None], tile("k", h, i, clamped, d), zero)
            v = torch.where(keep[:, None], tile("v", h, i, clamped, d), zero)
            do = torch.where(keep[:, None], tile("do", h, i, clamped, d), zero)
            lse = torch.where(keep, tile("lse", h, i, clamped).reshape(-1), zero)
            delta = torch.where(keep, tile("delta", h, i, clamped).reshape(-1), zero)
            masked = torch.where(keep, tile("mask", h, i, clamped).reshape(-1), zero) != 0
            s = f(supplies._mm(f(q * sm), k.T) + bias)
            s = torch.where(inside, s, snt)
            s = torch.where(masked[None, :], snt, s)
            p = f(torch.exp2(f(f(s - lse[:, None]) * supplies.INV_LN2)))
            db = db + f(p * (f(supplies._mm(do, v.T)) - delta[:, None]))
        out.view(-1)[CANON["db"](strides["db"], h, rows, rows.T).reshape(-1)] = f(db).reshape(-1)
    return out


@requires_mps
@pytest.mark.parametrize("sentinel", [-1e9, -supplies.INF, 0.0, 5.0, 1e9], ids=supplies._spell)
def test_whole_dbias_tiles_hold_the_source_s_values_past_n(sentinel):
    t = witness._inputs("b", seed=2103)
    fn = witness._variant(witness.KERNELS["b"], STORES["db"])
    dev = {name: x.to("mps") for name, x in t.items()}
    args = []
    for name in witness.ORDER["b"]:
        args += [dev[name], *dev[name].stride()]
    tiles = triton.cdiv(N, BLOCK)
    fn[(tiles, tiles, HC)](*args, witness.SM, sentinel, witness.HH, N, DIM, N, BLOCK, BLOCK)
    torch.mps.synchronize()
    supplies._same([dev["db"].cpu()], [_dbias_source(t, sentinel)], 3e-4)


@requires_mps
@pytest.mark.parametrize("name", ["v", "do", "k", "q"])
def test_dbias_past_n_with_a_value_that_is_not_finite(name):
    t = witness._inputs("b", seed=2104)
    t[name][1, 2, 3, 5] = supplies.INF
    fn = witness._variant(witness.KERNELS["b"], STORES["db"])
    dev = {key: x.to("mps") for key, x in t.items()}
    args = []
    for key in witness.ORDER["b"]:
        args += [dev[key], *dev[key].stride()]
    tiles = triton.cdiv(N, BLOCK)
    fn[(tiles, tiles, HC)](*args, witness.SM, 5.0, witness.HH, N, DIM, N, BLOCK, BLOCK)
    torch.mps.synchronize()
    supplies._same([dev["db"].cpu()], [_dbias_source(t, 5.0)], 3e-4)


# ---------------------------------------------------------------------------------------
# The makers
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "maker,roles",
    [
        ("kv_kernel", ("dk", "dv")),
        ("kv_kernel_simd", ("dk", "dv")),
        ("q_kernel", ("dq", "delta")),
        ("q_kernel_simd", ("dq", "delta")),
        ("b_kernel", ("db",)),
    ],
)
def test_a_maker_takes_only_its_own_roles_as_unmasked(maker, roles):
    import triton_msl.codegen._msl_templates as templates

    make = getattr(templates, "make_flash_attention_bwd_" + maker)
    for bad in (("other",), (roles[0], roles[0])):
        with pytest.raises(ValueError, match="unmasked backward stores"):
            make(32, 32, 32, arg_decls=["x"], bindings={}, unmasked=bad)
