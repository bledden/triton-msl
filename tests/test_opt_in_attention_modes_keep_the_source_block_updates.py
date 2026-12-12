"""The two opt-in dense attention modes never fuse two of the source's key blocks.

The dense matrix shader's key tile is 64 wide. A source whose key block is 32 updates its
running maximum, its denominator and its accumulator once per 32 keys, and the default
shader replays both updates. The opt-in half accumulators (``TRITON_MSL_FA_HALF_ACCUM=1``)
and the experimental fragment lowerings kept one fused update per tile. The two agree to
rounding on finite data, and differ where a block's own update is not finite: a first block
whose scores are all ``-inf`` leaves the source's row ``NaN`` (``exp2(-inf - -inf)``), and
the fused update, taking the tile's finite maximum, returned finite numbers.

Neither mode replays the source's blocks, so neither is used for such a kernel: the
launcher runs the default shader and says so. A 64-key source block, one update per tile in
the source too, keeps the half accumulators.
"""

import importlib.util
import pathlib
import warnings

import numpy as np
import pytest

try:
    import torch

    from triton_msl.codegen._fa_fragments import MODES, scope_reason
    from triton_msl.codegen._msl_templates import make_flash_attention_kernel_simdgroup as mk
    from triton_msl.codegen import generic_lowerer

    HAS = True
    HAS_GPU = torch.backends.mps.is_available()
except ImportError:
    HAS = False
    HAS_GPU = False
    MODES = ("off",)

requires = pytest.mark.skipif(not HAS, reason="triton_msl needed")
requires_gpu = pytest.mark.skipif(not HAS_GPU, reason="Metal GPU needed")
PREPARED = dict(head_dim=64, out_dtype="fp16", scale=0.125, source_kv_block=32, mask_tail_scores=False)


@requires
@pytest.mark.parametrize("block", ["source_kv_block", "source_block_ends", "sentinel_kv_block"])
@pytest.mark.parametrize("width", [8, 16, 32])
def test_the_maker_refuses_half_accumulators_over_a_narrower_source_block(block, width):
    extra = {block: width}
    if block == "source_block_ends":
        extra["source_causal_stop"] = False
    with pytest.raises(ValueError, match="one update per source key block"):
        mk(64, 32, 64, out_dtype="fp16", kernel_name="fa", half_accumulate=True, **extra)


@requires
@pytest.mark.parametrize(
    "extra", [dict(), dict(source_kv_block=64), dict(source_block_ends=64, source_causal_stop=False)]
)
def test_the_maker_keeps_half_accumulators_where_the_tile_is_one_source_block(extra):
    text = mk(64, 32, 64, out_dtype="fp16", kernel_name="fa", half_accumulate=True, **extra)
    assert "simdgroup_half8x8 o[4][TPG];" in text


@requires
@pytest.mark.parametrize("mode", [m for m in MODES if m != "off"])
def test_no_fragment_lowering_is_emitted_for_a_narrower_source_block(mode):
    assert scope_reason(**PREPARED) == "source-blocks"
    with pytest.raises(ValueError, match="source-blocks"):
        mk(BLOCK_M=32, BLOCK_N=64, kernel_name="fa", fragment_lowering=mode, **PREPARED)


@requires
def test_the_route_drops_the_half_accumulators_and_says_so(monkeypatch):
    monkeypatch.setenv("TRITON_MSL_FA_HALF_ACCUM", "1")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        assert generic_lowerer._fa_half_accumulate_for("f16", 32) is False
    assert len(seen) == 1 and "TRITON_MSL_FA_HALF_ACCUM" in str(seen[0].message) and "32" in str(seen[0].message)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        assert generic_lowerer._fa_half_accumulate_for("f16", 64) is True
        assert generic_lowerer._fa_half_accumulate_for("f16", None) is True
        assert generic_lowerer._fa_half_accumulate_for("f32", 32) is False
    assert not seen
    monkeypatch.delenv("TRITON_MSL_FA_HALF_ACCUM")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        assert generic_lowerer._fa_half_accumulate_for("f16", 32) is False
    assert not seen


# ------------------------------------------------------------------ through the public launcher
def _program(tag):
    path = pathlib.Path(__file__).with_name("test_flash_attention.py")
    spec = importlib.util.spec_from_file_location(f"opt_in_modes_src_{tag}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._flash_attn_fwd


@pytest.fixture
def cold_gpu_caches(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_MSL_CACHE_DIR", str(tmp_path / "msl"))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))


def _inputs(kind, n=64):
    torch.manual_seed(881)
    q, k, v = [torch.randn(1, 1, n, 64, dtype=torch.float16) * 0.25 for _ in range(3)]
    if kind == "first-block-all-minus-inf":
        # every score of the first 32 keys is -inf: the source's first update is exp2(-inf - -inf)
        q[..., 0] = 1.0
        k[0, 0, :32, 0] = float("-inf")
    return q, k, v


def _launch(fn, q, k, v, block_n, **options):
    n = q.shape[2]
    backing = torch.full((n * 64 + 32,), 117, dtype=torch.float16)
    out = backing[16:-16].view_as(q)
    out.fill_(float("nan") if not options.get("_poison_finite") else 3.0)
    options.pop("_poison_finite", None)
    kernel = fn[(n // 32, 1)](
        q, k, v, out, *q.stride(), *k.stride(), *v.stride(), *out.stride(), 1, 1, n,
        BLOCK_M=32, BLOCK_N=block_n, HEAD_DIM=64, IS_CAUSAL=False, **options,
    )  # fmt: skip
    torch.mps.synchronize()
    assert bool((backing[:16] == 117).all()) and bool((backing[-16:] == 117).all())
    text = next(val for val in kernel.asm.values() if isinstance(val, str) and "kernel void" in val)
    metadata = kernel.metadata._asdict() if hasattr(kernel.metadata, "_asdict") else vars(kernel.metadata)
    return out.numpy().copy(), text, metadata


@requires_gpu
@pytest.mark.parametrize("kind", ["finite", "first-block-all-minus-inf"])
def test_half_accumulate_opt_in_writes_the_default_bytes_for_a_32_key_source_block(cold_gpu_caches, monkeypatch, kind):
    q, k, v = _inputs(kind)
    monkeypatch.delenv("TRITON_MSL_FA_HALF_ACCUM", raising=False)
    default, default_text, _ = _launch(_program("default"), q, k, v, 32, _poison_finite=True)
    if kind != "finite":
        assert np.isnan(default).all(), "the source leaves every row NaN here"
    monkeypatch.setenv("TRITON_MSL_FA_HALF_ACCUM", "1")
    with pytest.warns(UserWarning, match="TRITON_MSL_FA_HALF_ACCUM"):
        opted, text, _ = _launch(_program("half"), q, k, v, 32, _poison_finite=True)
    assert "simdgroup_half8x8 o[4][TPG];" not in text and text == default_text
    assert np.array_equal(default.view(np.uint16), opted.view(np.uint16))


@requires_gpu
def test_half_accumulate_opt_in_still_applies_to_a_64_key_source_block(cold_gpu_caches, monkeypatch):
    q, k, v = _inputs("finite")
    monkeypatch.setenv("TRITON_MSL_FA_HALF_ACCUM", "1")
    opted, text, _ = _launch(_program("half64"), q, k, v, 64)
    assert "simdgroup_half8x8 o[4][TPG];" in text
    reference = torch.softmax(q.double() @ k.double().transpose(-1, -2) * 0.125, dim=-1) @ v.double()
    assert np.abs(opted.astype(np.float64) - reference.numpy()).max() < 2e-2


@requires_gpu
@pytest.mark.parametrize("mode", [m for m in MODES if m != "off"])
@pytest.mark.parametrize("kind", ["finite", "first-block-all-minus-inf"])
def test_a_requested_fragment_lowering_writes_the_default_bytes_and_records_why(
    cold_gpu_caches, monkeypatch, mode, kind
):
    monkeypatch.delenv("TRITON_MSL_FA_HALF_ACCUM", raising=False)
    q, k, v = _inputs(kind)
    fn = _program("fragments")
    default, default_text, _ = _launch(fn, q, k, v, 32, _poison_finite=True)
    if kind != "finite":
        assert np.isnan(default).all(), "the source leaves every row NaN here"
    asked, text, metadata = _launch(fn, q, k, v, 32, _poison_finite=True, experimental_fa_fragment_lowering=mode)
    assert metadata["fa_fragment_lowering"] == {"requested": mode, "selected": "off", "reason": "source-blocks"}
    assert text == default_text
    assert np.array_equal(default.view(np.uint16), asked.view(np.uint16))
