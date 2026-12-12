"""Variable-length attention follows the source's 32-key update, block for block.

The program in test_varlen_fa_routing.py takes one maximum over each block of 32 keys
before it forms P and adds P @ V. A shader that walks the keys in a different grouping
agrees with it on ordinary values and parts from it where an intermediate overflows: a
maximum late in a block scales down values that an earlier partial update would have
added unscaled. The reference here replays the source's recurrence in float32, block by
block, so a finite cell, an infinity and a NaN each have to appear where the source
puts them.
"""

import pytest
import torch
import triton

from test_varlen_fa_routing import _varlen_causal_fwd, _varlen_fwd, requires_mps

BLOCK = 32
HEADS = 2
BIG = 3.0e38


def _source_recurrence(q, k, v, lens_q, lens_k, scale, causal):
    """The kernel's loop on the CPU in float32: one update per block of 32 keys."""
    out = torch.empty_like(q)
    max_seqlen = max(max(lens_q), max(lens_k))
    q_start = k_start = 0
    for len_q, len_k in zip(lens_q, lens_k):
        for h in range(q.shape[1]):
            qs = q[q_start : q_start + len_q, h] * torch.tensor(scale, dtype=torch.float32)
            m = torch.full((len_q,), float("-inf"))
            denom = torch.zeros(len_q)
            acc = torch.zeros(len_q, q.shape[2])
            rows = torch.arange(len_q)[:, None]
            for start in range(0, max_seqlen, BLOCK):
                keys = torch.arange(start, start + BLOCK)
                live = keys < len_k
                kb = torch.zeros(BLOCK, q.shape[2])
                vb = torch.zeros(BLOCK, q.shape[2])
                n_live = int(live.sum())
                kb[:n_live] = k[k_start + start : k_start + start + n_live, h]
                vb[:n_live] = v[k_start + start : k_start + start + n_live, h]
                qk = qs @ kb.T
                keep = live[None, :] & (rows >= keys[None, :]) if causal else live[None, :].expand(len_q, -1)
                qk = torch.where(keep, qk, torch.tensor(float("-inf")))
                m_new = torch.maximum(m, qk.max(1).values)
                alpha = torch.exp(m - m_new)
                p = torch.exp(qk - m_new[:, None])
                denom = denom * alpha + p.sum(1)
                acc = acc * alpha[:, None] + p @ vb
                m = m_new
            out[q_start : q_start + len_q, h] = acc / denom[:, None]
        q_start += len_q
        k_start += len_k
    return out


def _launch(q, k, v, lens_q, lens_k, scale, causal):
    dim = q.shape[2]
    dev = [x.to("mps") for x in (q, k, v)]
    cu_q = torch.tensor([0, *torch.tensor(lens_q).cumsum(0).tolist()], dtype=torch.int32, device="mps")
    cu_k = torch.tensor([0, *torch.tensor(lens_k).cumsum(0).tolist()], dtype=torch.int32, device="mps")
    pool = torch.full((q.shape[0] + 1, HEADS, dim), -17.0, dtype=torch.float32, device="mps")
    out = pool[: q.shape[0]]
    out.fill_(-23.0)
    max_seqlen = max(max(lens_q), max(lens_k))
    kernel = _varlen_causal_fwd if causal else _varlen_fwd
    kernel[(triton.cdiv(max_seqlen, BLOCK), len(lens_q) * HEADS)](
        *dev,
        out,
        cu_q,
        cu_k,
        *dev[0].stride(),
        *dev[1].stride(),
        *dev[2].stride(),
        *out.stride(),
        HEADS,
        max_seqlen,
        scale,
        BLOCK,
        BLOCK,
        dim,
    )
    torch.mps.synchronize()
    got = pool.cpu()
    assert (got[-1] == -17.0).all(), "the row after the output was written"
    for host, device in zip((q, k, v), dev):
        assert host.numpy().tobytes() == device.cpu().numpy().tobytes(), "an input was written"
    return got[:-1]


def _same_cells(got, want, atol=1e-5):
    for name, where in (("NaN", torch.isnan), ("+inf", torch.isposinf), ("-inf", torch.isneginf)):
        assert torch.equal(where(got), where(want)), (
            f"{name} cells differ: shader {int(where(got).sum())}, source {int(where(want).sum())}"
        )
    finite = torch.isfinite(want)
    torch.testing.assert_close(got[finite], want[finite], rtol=2e-4, atol=atol)


SHAPES = [([48, 32], [48, 32]), ([40, 35], [70, 33]), ([33, 64], [17, 96])]
# The source indexes the head with tl.arange, so its width is a power of two.
DIMS = [8, 16, 32, 64, 128]


def _peaked(lens_q, lens_k, dim, block, offset):
    """One logit of 8 at ``offset`` in source block ``block``; the block's first two values near float max."""
    q = torch.zeros(sum(lens_q), HEADS, dim)
    k = torch.zeros(sum(lens_k), HEADS, dim)
    v = torch.zeros(sum(lens_k), HEADS, dim)
    q[:, :, 0] = 8.0
    start = 0
    for len_k in lens_k:
        first, peak = block * BLOCK, block * BLOCK + offset
        if peak < len_k:
            k[start + peak, :, 0] = 8.0
        v[start + first : start + min(first + 2, len_k)] = BIG
        v[start + min(first + 2, len_k) : start + len_k, :, 1::2] = -1.5
        start += len_k
    return q, k, v


@requires_mps
@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("shape", range(len(SHAPES)))
@pytest.mark.parametrize("block", [0, 1])
@pytest.mark.parametrize("offset", [0, 1, 2, 7, 8, 15, 16, 17, 24, 31])
def test_a_late_maximum_scales_the_whole_source_block(dim, causal, shape, block, offset):
    lens_q, lens_k = SHAPES[shape]
    q, k, v = _peaked(lens_q, lens_k, dim, block, offset)
    want = _source_recurrence(q, k, v, lens_q, lens_k, 0.125, causal)
    _same_cells(_launch(q, k, v, lens_q, lens_k, 0.125, causal), want)


@requires_mps
@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("shape", range(len(SHAPES)))
@pytest.mark.parametrize("case", ["random", "wide_logits", "cancelling", "dead_half", "dead_block", "dead_tail"])
def test_values_follow_the_source_recurrence(dim, causal, shape, case):
    lens_q, lens_k = SHAPES[shape]
    gen = torch.Generator().manual_seed(1000 * dim + 10 * shape + causal)
    q = torch.randn(sum(lens_q), HEADS, dim, generator=gen)
    k = torch.randn(sum(lens_k), HEADS, dim, generator=gen)
    v = torch.randn(sum(lens_k), HEADS, dim, generator=gen)
    scale, atol = dim**-0.5, 1e-5
    if case == "wide_logits":
        # Logits spread over hundreds: most probabilities underflow, each block's maximum moves.
        scale = 40.0 * dim**-0.5
    elif case == "cancelling":
        # Opposite values near float max under a late maximum: finite only when scaled first.
        # The two terms are near 1e35 and cancel, so what is left is the rounding of one
        # product (a fused multiply-add keeps it, a separate multiply drops it): the cells
        # must be finite and small beside the terms, not equal to the last bit.
        atol = 1e30
        q, k, v = _peaked(lens_q, lens_k, dim, 0, 20)
        v[:, :, 1::2] = 0.0
        start = 0
        for len_k in lens_k:
            v[start + 1] = -BIG
            start += len_k
    elif case in ("dead_half", "dead_block", "dead_tail"):
        # Keys whose score is -inf for every query: the first half of a block, a whole first
        # block (the source's exp(-inf - -inf) is a NaN it keeps), or the last key block.
        q[:, :, 0] = q[:, :, 0].abs() + 0.5
        start = 0
        for len_k in lens_k:
            lo, hi = {"dead_half": (0, 16), "dead_block": (0, 32), "dead_tail": (32, 64)}[case]
            k[start + min(lo, len_k) : start + min(hi, len_k), :, 0] = float("-inf")
            k[start + min(lo, len_k) : start + min(hi, len_k), :, 1:] = 0.0
            start += len_k
        q[:, :, 1:] *= 0.25
    want = _source_recurrence(q, k, v, lens_q, lens_k, scale, causal)
    _same_cells(_launch(q, k, v, lens_q, lens_k, scale, causal), want, atol)
