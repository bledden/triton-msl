"""CPU-only fragment composition tests. Run with --noconftest (root probes Metal).

No torch, framework import, native compiler, driver activation or device query.
The TTGIR parser/emitter is exercised; that is not a GPU correctness test.
"""

import hashlib
import json
from pathlib import Path

import pytest
from triton._C.libtriton import ir
from triton_msl.backend.compiler import MetalOptions
from triton_msl.codegen import _msl_templates, mlir_walker, msl_emitter
from triton_msl.codegen.generic_lowerer import GenericLowerer
from triton_msl.codegen._fa_fragments import MODES, row_loop
from triton_msl.codegen._msl_templates import make_flash_attention_kernel_simdgroup as maker

FIXTURES = Path(__file__).parent / "fixtures/fa_fragments"
ARMS = dict(off="C", expanded="C_U", private="S_U", output="B_U", **{"private-output": "SB_U", "shared": "F_U"})


def lower(mode, path=None):
    ctx = ir.context()
    ir.load_dialects(ctx)
    mod = ir.parse_mlir_module(str(path or FIXTURES / "_flash_attn_fwd.ttgir"), ctx)
    opts = MetalOptions(experimental_fa_fragment_lowering=mode)
    low = GenericLowerer(mlir_walker.walk_ttgir(mod, opts), opts)
    source = low.lower()
    metadata = {"num_warps": 4, "num_ctas": 1, "execution_contract": "controlled"}
    assert msl_emitter.emit_msl(mod, metadata, opts) == source
    return source, metadata, low


def test_option_cache_keys_and_default():
    assert MetalOptions().experimental_fa_fragment_lowering == "off"
    assert len({MetalOptions(experimental_fa_fragment_lowering=m).hash() for m in MODES}) == len(MODES)
    assert MetalOptions().hash() == MetalOptions(experimental_fa_fragment_lowering="off").hash()


@pytest.mark.parametrize("bad", [None, True, False, 1, [], "F_U", "SHARED", ""])
def test_unknown_or_coerced_options_refuse(bad):
    with pytest.raises(ValueError, match="experimental_fa_fragment_lowering"):
        MetalOptions(experimental_fa_fragment_lowering=bad)


@pytest.mark.parametrize("mode", MODES)
def test_real_lowerer_selects_the_default_source_for_every_requested_mode(mode, monkeypatch):
    """The reviewed source is a 32-key block in the 64-key tile, and every composition keeps
    one fused softmax update per tile where the source makes two. None replays the source's
    blocks, so none is selected (tests/test_opt_in_attention_modes_keep_the_source_block_updates.py
    has the device case): each request gets the default source and the reason. The reviewed
    composition texts stay in the fixtures as the record of what was measured."""
    # The reviewed "off" source is the scratch rescale. The route now selects the register
    # rescale in its place (test_attention_rescale_in_registers.py proves the bytes equal);
    # the switch restores the reviewed text.
    monkeypatch.setattr(_msl_templates, "_FA_RESCALE_IN_REGISTERS", False)
    source, metadata, low = lower(mode)
    assert source == (FIXTURES / "C.metal").read_text()
    assert low.effective_block_size == 256
    assert low._flash_attention == ("flash_attention", source, 256)
    if mode == "off":
        assert "fa_fragment_lowering" not in metadata
    else:
        assert metadata["fa_fragment_lowering"] == dict(requested=mode, selected="off", reason="source-blocks")
    assert "source KV tail: 32" in source
    assert "isfinite" in source and "? NAN" in source


@pytest.mark.parametrize(
    "mutation,reason",
    [
        ("scale", "scale"),
        ("initial", "source-initial-values"),
    ],
)
def test_real_source_neighbors_keep_original_route(tmp_path, mutation, reason):
    text = (FIXTURES / "_flash_attn_fwd.ttgir").read_text()
    if mutation == "scale":
        assert text.count("dense<1.250000e-01>") == 1
        text = text.replace("dense<1.250000e-01>", "dense<2.500000e-01>")
    else:
        old = "%cst_1 = arith.constant dense<0.000000e+00>"
        assert text.count(old) == 1
        text = text.replace(old, "%cst_1 = arith.constant dense<1.000000e+00>")
    path = tmp_path / "neighbor.ttgir"
    path.write_text(text)
    baseline, _, _ = lower("off", path)
    for mode in MODES[1:]:
        source, metadata, _ = lower(mode, path)
        assert source == baseline
        assert metadata["fa_fragment_lowering"] == dict(requested=mode, selected="off", reason=reason)


def test_half_accumulation_does_not_activate_composition(monkeypatch):
    # The reviewed source has a 32-key block: the opt-in half accumulators are not applied to
    # it either (they also keep one update per tile), and the route says so.
    monkeypatch.setenv("TRITON_MSL_FA_HALF_ACCUM", "1")
    with pytest.warns(UserWarning, match="TRITON_MSL_FA_HALF_ACCUM=1 is not applied"):
        baseline, _, _ = lower("off")
    assert "simdgroup_half8x8 o[4][TPG]" not in baseline
    with pytest.warns(UserWarning, match="TRITON_MSL_FA_HALF_ACCUM=1 is not applied"):
        source, metadata, _ = lower("shared")
    assert source == baseline
    assert metadata["fa_fragment_lowering"]["reason"] == "source-blocks"
    assert maker(64, 32, 64, out_dtype="fp16", half_accumulate=True, fragment_lowering="off")
    with pytest.raises(ValueError, match="fragment lowering outside prepared scope: precision"):
        maker(64, 32, 64, out_dtype="fp16", half_accumulate=True, fragment_lowering="shared")


@pytest.mark.parametrize(
    "updates",
    [
        dict(head_dim=128),
        dict(head_dim=64.0),
        dict(v_head_dim=64.0),
        dict(initial_values=(-0.0, 0.0)),
        dict(v_head_dim=128),
        dict(out_dtype="fp32"),
        dict(half_accumulate=True),
        dict(causal=True),
        dict(source_kv_block=64),
        dict(source_kv_block=None),
        dict(mask_tail_scores=True),
        dict(unmasked_kv=("V",)),
        dict(source_causal_stop=True),
        dict(initial_values=(1.0, 0.0)),
        dict(round_q="half"),
        dict(round_p="half"),
        dict(scale_chain=("half",)),
        dict(scale=0.25),
        dict(bias=True),
        dict(mask=True),
        dict(lse=True),
        dict(runtime_scale=True),
        dict(grid_3d=True),
        dict(runtime_neg_inf=True),
        dict(),  # the once-prepared scope itself: two source updates per tile
    ],
)
def test_direct_maker_cannot_expand_scope(updates):
    args = dict(head_dim=64, out_dtype="fp16", source_kv_block=32, mask_tail_scores=False)
    args.update(updates)
    with pytest.raises(ValueError, match="fragment lowering outside prepared scope"):
        maker(**args, fragment_lowering="shared")


@pytest.mark.parametrize("row", json.loads((FIXTURES / "baseline_emissions.json").read_text()))
def test_other_default_emissions_byte_identical(row):
    args = row["args"]
    for name in ("initial_values", "unmasked_kv", "scale_chain"):
        if name in args and args[name] is not None:
            args[name] = tuple(args[name])
    source = maker(**args)
    assert hashlib.sha256(source.encode()).hexdigest() == row["sha256"]


def test_renderer_expands_only_owned_placeholder():
    body = "\nfloat a = tg_alpha[@ROW@*8u];\no[@ROW@][t] *= a;\n"
    expected = "\n".join("{\n" + body.replace("@ROW@", str(i) + "u") + "\n}" for i in range(4))
    assert row_loop(body, True) == expected
    assert row_loop(body, False) == "for (uint rb=0u;rb<4u;rb++) {" + body.replace("@ROW@", "rb") + "}"
    with pytest.raises(ValueError, match="placeholder"):
        row_loop("a += 1;", True)


def test_fixture_provenance():
    for row in json.loads((FIXTURES / "provenance.json").read_text()):
        assert hashlib.sha256((FIXTURES / row["file"]).read_bytes()).hexdigest() == row["sha256"]


def test_source_value_proof_still_precedes_experimental_maker(tmp_path, monkeypatch):
    from triton_msl.codegen import _msl_templates
    from triton_msl.errors import MetalNonRecoverableError

    text = (FIXTURES / "_flash_attn_fwd.ttgir").read_text()
    old = "%acc_71 = arith.mulf %acc_40, %acc_70"
    assert text.count(old) == 1
    path = tmp_path / "wrong_recurrence.ttgir"
    path.write_text(text.replace(old, "%acc_71 = arith.addf %acc_40, %acc_70"))

    def must_not_emit(*args, **kwargs):
        pytest.fail("unproved source reached experimental maker")

    monkeypatch.setattr(_msl_templates, "make_flash_attention_kernel_simdgroup", must_not_emit)
    with pytest.raises(MetalNonRecoverableError):
        lower("shared", path)
