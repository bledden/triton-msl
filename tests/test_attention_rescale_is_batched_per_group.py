"""The float32 attention shader rescales its four accumulator fragments in one scratch round trip.

Each source key block multiplies the accumulator by alpha before its value product. The matrix
fragments cannot be scaled row by row in registers, so each SIMD group stores them to scratch it
alone owns, scales there and loads them back. Doing that one fragment at a time costs twelve group
barriers and four dependent round trips per source key block; doing the four together costs three
barriers and one. The arithmetic on every element is the same multiplication, so the bytes written
are the same. Where the larger scratch does not fit in the threadgroup memory the earlier form is
kept, byte for byte.
"""

import hashlib
import json
import re
from pathlib import Path

import pytest
from triton._C.libtriton import ir
from triton_msl.backend.compiler import MetalOptions
from triton_msl.codegen import _msl_templates, mlir_walker
from triton_msl.codegen._msl_templates import make_flash_attention_kernel_simdgroup as maker
from triton_msl.codegen.generic_lowerer import GenericLowerer

# The float32 flash-attention program of the fa512_f4_causal0 workload, as Triton 3.7.0 compiled it.
FP32 = Path(__file__).parent / "fixtures/fa_fragments/_flash_attn_fwd_fp32.ttgir"


def lower():
    ctx = ir.context()
    ir.load_dialects(ctx)
    module = ir.parse_mlir_module(str(FP32), ctx)
    options = MetalOptions()
    return GenericLowerer(mlir_walker.walk_ttgir(module, options), options).lower()


# The text hosted c585c53 emitted for this program (fa512_f4_causal0), one fragment at a time.
ONE_AT_A_TIME = "15976037eb8662d55d56d50fa5f3856cbe616106be8c2eefeba9104ee561c0ea"


ROW_LOOP = r"for \(uint rb=0u;rb<4u;rb\+\+\) \{(.*?)\n            \}"


def _emissions(monkeypatch):
    # The route now asks for the register form (test_attention_rescale_in_registers.py); these
    # tests are about the two scratch forms it replaces and falls back to.
    monkeypatch.setattr(_msl_templates, "_FA_RESCALE_IN_REGISTERS", False)
    together = lower()
    monkeypatch.setattr(_msl_templates, "_FA_RESCALE_FRAGMENTS_TOGETHER", False)
    apart = lower()
    return together, apart


def _threadgroup_bytes(source):
    total = 0
    for kind, names in re.findall(r"threadgroup\s+(float|half)\s+([^;]+);", source):
        for extent in re.findall(r"\[([^\]]+)\]", names):
            cells = 1
            for factor in extent.replace("u", "").split("*"):
                cells *= int(factor)
            total += cells * (4 if kind == "float" else 2)
    return total


def test_the_earlier_form_is_still_what_the_switch_selects(monkeypatch):
    _, apart = _emissions(monkeypatch)
    assert hashlib.sha256(apart.encode()).hexdigest() == ONE_AT_A_TIME


def test_four_fragments_share_one_round_trip(monkeypatch):
    together, apart = _emissions(monkeypatch)
    assert together != apart
    # Two source key blocks in the full-tile loop and two in the tail tile.
    stages = together.split("// source key block ")[1:]
    assert len(stages) == 4
    for stage in stages:
        rescale = stage[: stage.index("for (uint kk=")]  # the value loads and products follow
        stores = [
            m.start()
            for m in re.finditer(r"simdgroup_store\(o\[rb\]\[t\], on_scratch \+ sgitg\*256u \+ rb\*64u, 8u\);", rescale)
        ]
        loads = [
            m.start()
            for m in re.finditer(r"simdgroup_load\(o\[rb\]\[t\], on_scratch \+ sgitg\*256u \+ rb\*64u, 8u\);", rescale)
        ]
        barriers = [m.start() for m in re.finditer(r"simdgroup_barrier\(mem_flags::mem_threadgroup\);", rescale)]
        scale = rescale.index(
            "on_scratch[sgitg*256u+rb*64u+e] = float(on_scratch[sgitg*256u+rb*64u+e] * float(isfinite(a) ? a : 0.0f));"
        )
        assert len(stores) == len(loads) == 1 and len(barriers) == 3
        # store, barrier, scale, barrier, load, barrier
        assert stores[0] < barriers[0] < scale < barriers[1] < loads[0] < barriers[2]
        # Three loops over the four fragments, and no barrier inside any of them.
        loops = re.findall(ROW_LOOP, rescale, flags=re.S)
        assert len(loops) == 3 and not any("barrier" in body for body in loops)
    # One fragment at a time: a single loop over the fragments with the three barriers inside it.
    for stage in apart.split("// source key block ")[1:]:
        loops = re.findall(ROW_LOOP, stage[: stage.index("for (uint kk=")], flags=re.S)
        assert len(loops) == 1 and loops[0].count("simdgroup_barrier(") == 3


def test_each_group_owns_its_scratch_and_the_working_set_fits(monkeypatch):
    together, apart = _emissions(monkeypatch)
    assert "threadgroup float on_scratch[8 * 256];" in together
    assert "threadgroup float on_scratch[8 * 64];" in apart
    owned = [
        {group * 256 + row * 64 + lane + step for row in range(4) for lane in range(32) for step in (0, 32)}
        for group in range(8)
    ]
    for group, cells in enumerate(owned):
        assert cells == set(range(group * 256, (group + 1) * 256))
    assert _threadgroup_bytes(together) == _threadgroup_bytes(apart) + 8 * (256 - 64) * 4
    assert _threadgroup_bytes(together) <= 32768


def test_everything_outside_the_rescale_is_unchanged(monkeypatch):
    together, apart = _emissions(monkeypatch)

    def outside(source):
        source = source.replace("on_scratch[8 * 256]", "on_scratch[8 * 64]")
        return re.sub(
            r"(// source key block \d of this tile: acc \* alpha, then its value product\n).*?(?=\n *for \(uint kk=)",
            r"\1",
            source,
            flags=re.S,
        )

    assert outside(together) == outside(apart)


@pytest.mark.parametrize(
    "args",
    [
        # 27,136 bytes one at a time; the shared scratch would need 33,280 of the 32,768.
        dict(head_dim=96, out_dtype="fp32", source_kv_block=32, mask_tail_scores=False),
        # A half accumulator keeps its own form.
        dict(head_dim=64, out_dtype="fp16", source_kv_block=32, mask_tail_scores=False, half_accumulate=True),
    ],
)
def test_where_it_does_not_apply_the_text_is_the_earlier_one(monkeypatch, args):
    selected = maker(**args)
    monkeypatch.setattr(_msl_templates, "_FA_RESCALE_FRAGMENTS_TOGETHER", False)
    assert maker(**args) == selected
    assert "sgitg*256u + rb*64u" not in selected or args["out_dtype"] == "fp16"


PINNED = json.loads((FP32.parent / "baseline_emissions.json").read_text())


@pytest.mark.parametrize("row", [row for row in PINNED if "one_fragment_at_a_time_sha256" in row])
def test_every_pinned_emission_that_changed_was_the_earlier_text_before(monkeypatch, row):
    args = dict(row["args"])
    for name in ("initial_values", "unmasked_kv", "scale_chain"):
        if args.get(name) is not None:
            args[name] = tuple(args[name])
    assert args["out_dtype"] == "fp32" and not args.get("half_accumulate")
    assert hashlib.sha256(maker(**args).encode()).hexdigest() == row["sha256"]
    monkeypatch.setattr(_msl_templates, "_FA_RESCALE_FRAGMENTS_TOGETHER", False)
    assert hashlib.sha256(maker(**args).encode()).hexdigest() == row["one_fragment_at_a_time_sha256"]


def test_no_other_pinned_emission_depends_on_the_switch(monkeypatch):
    monkeypatch.setattr(_msl_templates, "_FA_RESCALE_FRAGMENTS_TOGETHER", False)
    for row in PINNED:
        if "one_fragment_at_a_time_sha256" in row:
            continue
        args = dict(row["args"])
        for name in ("initial_values", "unmasked_kv", "scale_chain"):
            if args.get(name) is not None:
                args[name] = tuple(args[name])
        assert hashlib.sha256(maker(**args).encode()).hexdigest() == row["sha256"]


def _device():
    torch = pytest.importorskip("torch")
    if not (hasattr(torch, "mps") and torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")):
        pytest.skip("needs the Metal device")
    return torch


def _cases(torch):
    """(name, q, k, v): ordinary values and the special values a source key block can meet."""
    generator = torch.Generator().manual_seed(20261211)
    shape = (1, 2, 128, 64)

    def normal(scale=1.0):
        return torch.randn(shape, generator=generator, dtype=torch.float32) * scale

    cases = [("ordinary", normal(), normal(), normal())]
    q, k, v = normal(), normal(), normal(1e30)
    cases.append(("a value product that overflows", q, k, v))
    q, k, v = normal(), normal(), normal()
    v[0, 0, 40, 3] = float("inf")
    v[0, 1, 70, 5] = float("nan")
    cases.append(("an infinite and a NaN value", q, k, v))
    q, k, v = normal(), normal(), normal()
    k[0, 0, 32:64] = float("inf")
    q[0, 0, 5] = -q[0, 0, 5].abs()
    cases.append(("a key block that scores at an infinity", q, k, v))
    q, k, v = normal(40.0), normal(40.0), normal()
    cases.append(("scores far apart, so alpha underflows", q, k, v))
    q, k, v = normal(), normal(), normal()
    v[0, :, :, 7] = -0.0
    q[0, 1, 9] = 0.0
    cases.append(("negative zeros", q, k, v))
    return cases


def test_both_forms_write_the_same_bytes(monkeypatch):
    torch = _device()
    together, apart = _emissions(monkeypatch)
    libraries = [torch.mps.compile_shader(source) for source in (together, apart)]
    for name, q, k, v in _cases(torch):
        q, k, v = (x.to("mps") for x in (q, k, v))
        written = []
        for library in libraries:
            out = torch.full_like(q, float("nan"))
            library._flash_attn_fwd(
                q, k, v, out,
                *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *out.stride()[:3],
                q.shape[1], q.shape[2],
                threads=((q.shape[2] // 32) * 256, q.shape[0] * q.shape[1], 1),
                group_size=(256, 1, 1),
            )  # fmt: skip
            torch.mps.synchronize()
            written.append(out.cpu().numpy().tobytes())
        assert written[0] == written[1], name
