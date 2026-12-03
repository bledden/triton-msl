"""A backward attention kernel with a write its maker does not replay is refused.

The backward makers replace a recognised kernel wholesale: they read the tensors the source
reads and store each output once. The address witness compares every source access with its
role's address, so a second store to an output's own tile passed it, and the maker then left
that store out. ``_bwd_q`` with its delta overwritten inside the key loop was emitted as the
plain kernel (found while testing a store between two K loads): the source's delta is the
value stored last, the maker's is the row sum.

Each variant below adds one write to trifast's kernels (copied in tests/test_fa_bwd_routing.py)
and has to be refused, on the CPU, before any shader exists.
"""

import pytest
import triton
import triton.language as tl

import tests.test_fa_bwd_address_witness as witness
import tests.test_fa_bwd_routing as routing
from tests.test_fa_bwd_routing import _build_lowerer
from triton_msl.errors import MetalNonRecoverableError

Q_LOOP_END = "        k_ptrs += BLOCK_K * stride_kn\n"
KV_LOOP_END = "        q_ptrs += BLOCK_J * stride_qn\n"
B_LOOP_END = "        q_ptrs += stride_qm * BLOCK_I\n"
Q_DELTA = "    tl.store(d_ptrs, delta.to(input_dtype), mask=mask_j)\n"
Q_DQ = "    tl.store(dq_ptrs, dq_block.to(input_dtype), mask=mask_j[:, None])\n"
KV_DV = "    tl.store(dv_ptrs, dv_block.to(input_dtype), mask_k[:, None])\n"
B_DB = "    tl.store(db_ptrs, db_block.to(input_dtype), mask=mask_j[:, None] & mask_k[None, :])\n"


def _before(anchor, line):
    return (anchor, line + anchor)


def _after(anchor, line):
    return (anchor, anchor + line)


VARIANTS = {
    # The source's delta is what the loop stored last, not the row sum.
    "q_delta_overwritten_in_the_loop": ("q", _before(Q_LOOP_END, "        tl.store(d_ptrs, sm_denom, mask=mask_j)\n")),
    "q_delta_overwritten_after_its_store": ("q", _after(Q_DELTA, "    tl.store(d_ptrs, sm_denom, mask=mask_j)\n")),
    "q_delta_overwritten_last": ("q", _after(Q_DQ, "    tl.store(d_ptrs, sm_denom, mask=mask_j)\n")),
    "q_dq_overwritten_last": ("q", _after(Q_DQ, "    tl.store(dq_ptrs, q_block, mask=mask_j[:, None])\n")),
    "q_dq_tile_written_in_the_loop": (
        "q",
        _before(Q_LOOP_END, "        tl.store(dq_ptrs, k_block, mask=mask_j[:, None])\n"),
    ),
    # The same two stores, one of them once per iteration: not at all when the loop does not run.
    "q_delta_stored_in_the_loop": ("q", (Q_DELTA, ""), _before(Q_LOOP_END, "    " + Q_DELTA)),
    "q_delta_accumulated_atomically": ("q", _after(Q_DELTA, "    tl.atomic_add(d_ptrs, sm_denom, mask=mask_j)\n")),
    "kv_dv_overwritten_last": (
        "kv",
        _after(KV_DV, "    tl.store(dv_ptrs, dk_block.to(input_dtype), mask_k[:, None])\n"),
    ),
    "kv_dv_written_in_the_loop": (
        "kv",
        _before(KV_LOOP_END, "        tl.store(dv_ptrs, dv_block.to(input_dtype), mask_k[:, None])\n"),
    ),
    "kv_delta_accumulated_atomically": (
        "kv",
        _before(KV_LOOP_END, "        tl.atomic_add(d_ptrs, delta, mask=mask_j)\n"),
    ),
    "b_db_overwritten_last": (
        "b",
        _after(B_DB, "    tl.store(db_ptrs, (db_block * 2).to(input_dtype), mask=mask_j[:, None] & mask_k[None, :])\n"),
    ),
    "b_db_written_in_the_loop": (
        "b",
        _before(
            B_LOOP_END, "        tl.store(db_ptrs, dscores.to(input_dtype), mask=mask_j[:, None] & mask_k[None, :])\n"
        ),
    ),
    "b_delta_accumulated_atomically": ("b", _before(B_LOOP_END, "        tl.atomic_add(d_ptrs, delta, mask=mask_j)\n")),
}
CONSTANTS = dict(DIM=32, CLOSEST_N=48, BLOCK_J=32, BLOCK_K=32)


def _lower(kind, *edits):
    return _lower_fn(witness._variant(witness.KERNELS[kind], *edits))


def _lower_fn(fn):
    signature = {
        name: ("*i8" if name in ("mask_ptr", "m_ptr") else "*fp32")
        if name.endswith("_ptr")
        else ("fp32" if name in ("sm_scale", "neg_inf") else "i32")
        for name in fn.arg_names
        if name not in CONSTANTS
    }
    return _build_lowerer(fn, signature, CONSTANTS).lower()


@pytest.mark.parametrize("kind", ["kv", "q", "b"])
def test_the_plain_kernels_are_lowered_by_their_makers(kind):
    assert "FA-2 backward" in _lower(kind)


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_a_write_the_maker_does_not_replay_refuses(name):
    kind, *edits = VARIANTS[name]
    with pytest.raises(MetalNonRecoverableError):
        _lower(kind, *edits)


# With one query row and one key the loop is specialised away, and every load and store of the
# kernel stands in one block. K read twice is then one tile only when no store lies between
# the two loads.
SCORES = '        scores = tl.dot(q_block, tl.trans(k_block), b_block, input_precision="ieee")\n'
KT_LOAD = (
    "        kt_block = tl.load(base_k_ptr + (d_idxs[:, None] * stride_kd)"
    " + ((k_idxs + start_k)[None, :] * stride_kn), mask_k[None, :])\n"
)
KT_SCALE = "        kt_block = kt_block * tl.full([1], value=sm_scale, dtype=input_dtype)\n"
KT_DOT = '        scores = tl.dot(q_block, kt_block, b_block, input_precision="ieee")\n'


def _lower_single_row(*edits):
    fn = witness._variant(witness.KERNELS["q"], *edits)
    constants = dict(CONSTANTS, N=1)
    signature = {
        name: ("*i8" if name == "mask_ptr" else "*fp32")
        if name.endswith("_ptr")
        else ("fp32" if name in ("sm_scale", "neg_inf") else "i32")
        for name in fn.arg_names
        if name not in constants
    }
    return _build_lowerer(fn, signature, constants).lower()


def test_k_read_twice_in_the_single_row_kernel_is_one_tile():
    assert "FA-2 backward dQ" in _lower_single_row()
    assert "FA-2 backward dQ" in _lower_single_row((SCORES, KT_LOAD + KT_SCALE + KT_DOT))


def test_a_store_between_the_two_k_loads_of_the_single_row_kernel_refuses():
    between = "    " + Q_DELTA + KT_LOAD + KT_SCALE + KT_DOT
    with pytest.raises(MetalNonRecoverableError, match="no store between the two K loads"):
        _lower_single_row((Q_DELTA, ""), (SCORES, between))


# An effect need not be a store or an atomic of the kernel's own body: a helper that is not
# inlined stores through a call, a print is an effect, and so is assembly that is not pure.
@triton.jit(noinline=True)
def _side_store(base, stride, start, n):
    rows = start + tl.arange(0, 32)
    tl.store(base + rows * stride, 7.0, mask=rows < n)


@triton.jit(noinline=True)
def _side_update(base, stride, start, n):
    rows = start + tl.arange(0, 32)
    tl.atomic_add(base + rows * stride, 7.0, mask=rows < n)


routing._side_store, routing._side_update = _side_store, _side_update
ASSEMBLY = (
    "    _x = tl.inline_asm_elementwise('mov.u32 $0, $1;', '=r,r', "
    "[sm_denom.to(tl.int32, bitcast=True)], dtype=tl.int32, is_pure=False, pack=1)\n"
)
OTHER_EFFECTS = {
    "q_delta_stored_by_a_called_helper": ("q", _after(Q_DQ, "    _side_store(base_d_ptr, stride_dn, start_j, N)\n")),
    "q_delta_updated_by_a_called_helper": ("q", _after(Q_DQ, "    _side_update(base_d_ptr, stride_dn, start_j, N)\n")),
    "kv_dv_stored_by_a_called_helper": ("kv", _after(KV_DV, "    _side_store(base_dv_ptr, stride_dvn, start_k, N)\n")),
    "q_prints": ("q", _after(Q_DQ, "    tl.device_print('dq', dq_block)\n")),
    "q_assembly_that_is_not_pure": ("q", _after(Q_DQ, ASSEMBLY)),
}


@pytest.mark.parametrize("name", sorted(OTHER_EFFECTS))
def test_an_effect_that_is_neither_a_store_nor_an_atomic_refuses(name):
    kind, edit = OTHER_EFFECTS[name]
    with pytest.raises(MetalNonRecoverableError):
        _lower(kind, edit)


# Minus zero is not the zero the makers hold: an accumulator that starts from -0.0 ends at
# -0.0 where every term is a minus zero, and a whole-tile store shows that sign past N. The
# frontend turns the literal -0.0 into +0.0, so the constant is made by folding 0.0 * -1.0.
MINUS_ZERO = {
    "q": (
        "dq_block = tl.zeros([BLOCK_J, DIM], dtype=tl.float32)",
        "dq_block = tl.zeros([BLOCK_J, DIM], dtype=tl.float32) * -1.0",
    ),
    "kv": (
        "dv_block = tl.zeros([BLOCK_K, DIM], dtype=tl.float32)",
        "dv_block = tl.zeros([BLOCK_K, DIM], dtype=tl.float32) * -1.0",
    ),
    "b": (
        "db_block = tl.zeros([BLOCK_J, BLOCK_K], dtype=tl.float32)",
        "db_block = tl.zeros([BLOCK_J, BLOCK_K], dtype=tl.float32) * -1.0",
    ),
}


@pytest.mark.parametrize("kind", sorted(MINUS_ZERO))
def test_an_accumulator_that_starts_from_minus_zero_refuses(kind):
    from triton_msl.codegen._lowerer_emission import _all_ops

    fn = witness._variant(witness.KERNELS[kind], MINUS_ZERO[kind])
    with pytest.raises(MetalNonRecoverableError, match="literal zero|could not be resolved"):
        _lower_fn(fn)
    # The kernel does hold a minus-zero constant: the refusal is of that, not of a multiply.
    signature = {
        name: ("*i8" if name in ("mask_ptr", "m_ptr") else "*fp32")
        if name.endswith("_ptr")
        else ("fp32" if name in ("sm_scale", "neg_inf") else "i32")
        for name in fn.arg_names
        if name not in CONSTANTS
    }
    graph = _build_lowerer(fn, signature, CONSTANTS).graph
    values = [op.attrs.get("value") for op in _all_ops(graph.ops) if op.op == "arith.constant"]
    assert any(isinstance(v, float) and v == 0.0 and str(v).startswith("-") for v in values)
    assert not any(op.op == "arith.mulf" and "-1" in str(op.attrs) for op in _all_ops(graph.ops))
