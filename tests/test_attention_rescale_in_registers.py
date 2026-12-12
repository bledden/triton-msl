"""Dense attention multiplies its accumulator by alpha in registers, and writes the same bytes.

Each source key block multiplies the float32 accumulator by its rows' alphas before its value
product. The scratch form stores the fragments, scales the cells and loads them back. The register
form writes each row's alpha into all eight columns of a tile the softmax has finished with, loads
that as a fragment of the accumulator's own type and multiplies the two fragments' thread elements.
Two fragments of one type hold a matrix cell in the same thread's same element, so every cell meets
its own row's alpha: the same single float32 multiplication, hence the same bytes, on ordinary and
on exceptional values. The maker keeps the scratch form unless a route asks for the other.
"""

import re

import pytest
from triton_msl.codegen import _msl_templates
from triton_msl.codegen._msl_templates import make_flash_attention_kernel_simdgroup as maker

from test_attention_rescale_is_batched_per_group import _device, lower

SOURCE_BLOCKS = dict(source_kv_block=32, unmasked_kv=("K", "V"))
VARIANTS = {
    "one update per tile": {},
    "two source blocks": SOURCE_BLOCKS,
    "causal": dict(causal=True),
    "causal, two source blocks": dict(causal=True, mask_tail_scores=True, source_causal_stop=True, **SOURCE_BLOCKS),
}
WIDTHS = [(8, 8), (32, 32), (64, 64), (128, 64), (128, 128), (192, 128)]


def _forms(**args):
    return maker(register_rescale=True, **args), maker(**args)


@pytest.fixture
def cellwise(monkeypatch):
    """The device's answer, given: these tests read shader text and need no device."""
    from triton_msl.backend import _fragment_product

    monkeypatch.setattr(_fragment_product, "_answer", True)
    return _fragment_product


def test_the_route_selects_it_and_the_switch_restores_the_scratch_form(monkeypatch, cellwise):
    registers = lower()
    monkeypatch.setattr(_msl_templates, "_FA_RESCALE_IN_REGISTERS", False)
    scratch = lower()
    assert "thread_elements() *= coeff.thread_elements()" in registers
    assert "thread_elements" not in scratch and "on_scratch[8 * 256]" in scratch


@pytest.mark.parametrize("dtype", ["fp32", "fp16"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_coefficients_are_published_after_the_last_partial_read_and_before_the_loads(dtype, variant):
    registers, scratch = _forms(head_dim=64, out_dtype=dtype, **VARIANTS[variant])
    blocks = 2 if "source_kv_block" in VARIANTS[variant] else 1
    arrays = ("tg_pmax", "tg_psum")[:blocks]
    # The same threadgroup barriers as the scratch form, and no SIMD-group barrier for the rescale.
    assert registers.count("threadgroup_barrier(") == scratch.count("threadgroup_barrier(")
    assert registers.count("simdgroup_barrier(") < scratch.count("simdgroup_barrier(")
    writes = [m.start() for m in re.finditer(r"tg_p(?:max|sum)\[lid\] = isfinite\(a\) \? a : 0\.0f;", registers)]
    assert len(writes) == 2 * blocks  # the full-tile loop and the tail tile
    for at in writes:
        before, after = registers[:at], registers[at:]
        # A barrier separates the write from the last read of either partial before it...
        last_read = max(
            before.rfind("tg_pmax[r*8u+j]"), before.rfind("tg_psum[r*8u+j]"), before.rfind("tg_pmax[pr*8u+j]")
        )
        assert "threadgroup_barrier(" in before[last_read:]
        # ...and from the first fragment load after it.
        assert after.index("threadgroup_barrier(") < after.index("simdgroup_load(coeff")
    for block, array in enumerate(arrays):
        loads = re.findall(rf"simdgroup_load\(coeff, {array} \+ (\d+)u, 8u\); o\[(\d)\]\[t\]", registers)
        assert sorted(set(loads), key=lambda cell: int(cell[1])) == [(str(row * 64), str(row)) for row in range(4)]
    if blocks == 1:
        assert "tg_psum + " not in registers
    # Each of the 256 threads writes cell lid = row * 8 + column with its row's alpha.
    assert "NT = 256u" in registers and f"tg_alpha[pr*{blocks}u + 0u]" in registers


@pytest.mark.parametrize(
    "args",
    [
        dict(head_dim=64, out_dtype="fp16", half_accumulate=True),  # half accumulators
        dict(head_dim=64, out_dtype="fp32", source_kv_block=16, unmasked_kv=("K", "V")),  # four source blocks a tile
    ],
)
def test_where_it_does_not_apply_the_text_is_the_scratch_form(args):
    registers, scratch = _forms(**args)
    assert registers == scratch


@pytest.mark.parametrize("dtype,width", [("fp16", (192, 128)), ("fp16", (128, 128)), ("fp32", (64, 128))])
def test_with_two_output_tiles_the_value_stage_is_written_out_for_each(dtype, width):
    """A loop variable indexing the accumulator keeps the array in memory (6 us slower a call on
    the latent-attention shape than the scratch form); a literal index keeps it in registers."""
    d, dv = width
    registers, scratch = _forms(head_dim=d, v_head_dim=dv, out_dtype=dtype, **SOURCE_BLOCKS)
    assert "TPG = 2u" in registers
    for tile in (0, 1):
        assert registers.count(f"{{ const uint t = {tile}u;") == 2  # the full-tile loop and the tail tile
    stages = registers.split("{ const uint t = ")[1:]
    assert len(stages) == 4 and all("coeff.thread_elements()" in stage for stage in stages)
    # No rescale is left inside a loop over t, and the loops without one are as they were.
    for loop in registers.split("for (uint t=0u;t<TPG;t++) {")[1:]:
        assert "coeff.thread_elements()" not in loop.split("for (uint t=0u;t<TPG;t++) {")[0][:400]
    assert registers.count("for (uint t=0u;t<TPG;t++) {") == scratch.count("for (uint t=0u;t<TPG;t++) {") - 2
    one_tile, _ = _forms(head_dim=64, out_dtype=dtype, **SOURCE_BLOCKS)
    assert "const uint t = " not in one_tile


def test_the_maker_default_keeps_the_scratch_form():
    assert "thread_elements" not in maker(head_dim=64, out_dtype="fp32", **SOURCE_BLOCKS)


def test_a_device_that_does_not_multiply_cell_by_cell_keeps_the_scratch_form(monkeypatch, cellwise):
    registers = lower()
    monkeypatch.setattr(cellwise, "_answer", False)
    scratch = lower()
    assert "thread_elements" in registers and "thread_elements" not in scratch
    monkeypatch.setattr(_msl_templates, "_FA_RESCALE_IN_REGISTERS", False)
    assert lower() == scratch


def test_the_device_check_answers_and_can_say_no(monkeypatch):
    """On the device: the real kernel says yes; a coefficient loaded transposed, from the wrong
    rows, or a kernel that does not compile, says no."""
    _device()
    from triton_msl.backend import _fragment_product as check

    good = "simdgroup_load(coeff, tg_c + 64u, 8u);"
    assert check._KERNEL.count(good) == 1 and check._probe() is True
    for bad in (
        check._KERNEL.replace(good, "simdgroup_load(coeff, tg_c + 64u, 8u, ulong2(0, 0), true);"),
        check._KERNEL.replace(good, "simdgroup_load(coeff, tg_c + 56u, 8u);"),
        check._KERNEL.replace("thread_elements", "thread_elements_gone"),
    ):
        monkeypatch.setattr(check, "_KERNEL", bad)
        monkeypatch.setattr(check, "_answer", None)
        assert check.fragment_product_is_cellwise() is False


def _values(torch, dtype, n, d, dv):
    """(name, q, k, v): ordinary values and the special values a source key block can meet."""
    generator = torch.Generator().manual_seed(20261212 + n + d)
    big = 1e30 if dtype == torch.float32 else 3e4

    def normal(width, scale=1.0):
        return (torch.randn((1, 2, n, width), generator=generator) * scale).to(dtype)

    cases = [("ordinary", normal(d), normal(d), normal(dv))]
    cases.append(("a value product that overflows", normal(d), normal(d), normal(dv, big)))
    q, k, v = normal(d), normal(d), normal(dv)
    v[0, 0, n // 3, 3] = float("inf")
    v[0, 1, n // 2, 5] = float("nan")
    cases.append(("an infinite and a NaN value", q, k, v))
    q, k, v = normal(d), normal(d), normal(dv)
    k[0, 0, n // 2 : n // 2 + 16] = float("inf")
    q[0, 0, 5] = -q[0, 0, 5].abs()
    cases.append(("a key block that scores at an infinity", q, k, v))
    cases.append(("scores far apart, so alpha underflows", normal(d, 40.0), normal(d, 40.0), normal(dv)))
    q, k, v = normal(d), normal(d), normal(dv)
    v[0, :, :, 7] = -0.0
    q[0, 1, 9] = 0.0
    cases.append(("negative zeros", q, k, v))
    q, k, v = normal(d), normal(d), normal(dv, big)
    k[0, :, n - 7] = k[0, :, n - 7] * 30
    cases.append(("large values under a late maximum", q, k, v))
    return cases


@pytest.mark.parametrize("dtype", ["fp32", "fp16"])
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("n", [32, 96, 128, 200])
def test_both_forms_write_the_same_bytes(dtype, variant, width, n):
    torch = _device()
    d, dv = width
    args = dict(head_dim=d, v_head_dim=dv, out_dtype=dtype, **VARIANTS[variant])
    if "source_kv_block" in args and n % 32:
        pytest.skip("this proof is for whole source key blocks")
    try:
        registers, scratch = _forms(**args)
    except ValueError as refusal:
        assert "threadgroup memory" in str(refusal)
        pytest.skip("the working set does not fit at this width")
    assert registers != scratch
    libraries = [torch.mps.compile_shader(source) for source in (registers, scratch)]
    for name, q, k, v in _values(torch, torch.float32 if dtype == "fp32" else torch.float16, n, d, dv):
        q, k, v = (x.to("mps") for x in (q, k, v))
        written = []
        for library in libraries:
            pool = torch.full((2, *v.shape[1:]), -17.0, dtype=v.dtype, device="mps")
            out = pool[:1]
            out.fill_(float("nan") if name != "an infinite and a NaN value" else -23.0)
            library.flash_attention(
                q, k, v, out,
                *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *out.stride()[:3],
                q.shape[1], n,
                threads=(-(-n // 32) * 256, q.shape[0] * q.shape[1], 1),
                group_size=(256, 1, 1),
            )  # fmt: skip
            torch.mps.synchronize()
            host = pool.cpu()
            assert (host[1] == -17.0).all(), name
            written.append(host[0].numpy().tobytes())
        assert written[0] == written[1], name


def _varlen_forms(torch, dtype, dim, causal, monkeypatch, tmp_path):
    """The variable-length program's two shader texts, lowered from the TTGIR Triton compiled."""
    import triton
    from triton._C.libtriton import ir
    from triton_msl.backend.compiler import MetalOptions
    from triton_msl.codegen import mlir_walker
    from triton_msl.codegen.generic_lowerer import GenericLowerer

    import test_varlen_fa_routing as programs

    # A JIT function of its own: the shared one holds every variant other tests compiled.
    kernel = triton.jit((programs._varlen_causal_fwd if causal else programs._varlen_fwd).fn)
    x = torch.zeros((32, 2, dim), dtype=dtype, device="mps")
    cu = torch.tensor([0, 32], dtype=torch.int32, device="mps")
    kernel[(1, 2)](
        x,
        x,
        x,
        torch.empty_like(x),
        cu,
        cu,
        *x.stride(),
        *x.stride(),
        *x.stride(),
        *x.stride(),
        2,
        32,
        0.125,
        32,
        32,
        dim,
    )
    torch.mps.synchronize()
    compiled = [k for cache in kernel.device_caches.values() for k in cache[0].values()]
    assert len(compiled) == 1
    ttgir = compiled[0].asm["ttgir"]

    def lower():
        ctx = ir.context()
        ir.load_dialects(ctx)
        path = tmp_path / "varlen.ttgir"
        path.write_text(ttgir)
        module = ir.parse_mlir_module(str(path), ctx)
        options = MetalOptions()
        lowerer = GenericLowerer(mlir_walker.walk_ttgir(module, options), options)
        return lowerer.lower(), lowerer.graph.func_name

    registers, name = lower()
    monkeypatch.setattr(_msl_templates, "_FA_RESCALE_IN_REGISTERS", False)
    scratch, _ = lower()
    return registers, scratch, name


@pytest.mark.parametrize("dtype", ["fp32", "fp16"])
@pytest.mark.parametrize("dim", [8, 32, 64])
@pytest.mark.parametrize("causal", [False, True])
def test_variable_length_forms_write_the_same_bytes(dtype, dim, causal, monkeypatch, tmp_path):
    import test_varlen_fa_routing as programs

    torch = _device()
    td = torch.float32 if dtype == "fp32" else torch.float16
    registers, scratch, name = _varlen_forms(torch, td, dim, causal, monkeypatch, tmp_path)
    assert "o_acc[et].thread_elements() *= coeff.thread_elements();" in registers
    assert "thread_elements" not in scratch and registers != scratch
    assert registers.count("threadgroup_barrier(") == scratch.count("threadgroup_barrier(")
    libraries = [getattr(torch.mps.compile_shader(source), name) for source in (registers, scratch)]
    # Triton folds an integer argument equal to 1 into the program and numbers the rest, so
    # the shader declares one buffer for each argument that is left.
    declared = len(re.findall(r"\[\[buffer\(\d+\)\]\]", registers))
    assert declared == len(re.findall(r"\[\[buffer\(\d+\)\]\]", scratch))
    cu_q = torch.tensor([0, 40, 75, 139], dtype=torch.int32, device="mps")
    cu_k = torch.tensor([0, 70, 103, 120], dtype=torch.int32, device="mps")
    for case, q, k, v in _values(torch, td, 139, dim, dim):
        q, k, v = (x[0].transpose(0, 1).contiguous() for x in (q, k, v))  # [tokens, heads, dim]
        k, v = k[:120].contiguous(), v[:120].contiguous()
        q, k, v = (x.to("mps") for x in (q, k, v))
        written = []
        for launch in libraries:
            pool = torch.full((140, 2, dim), -17.0, dtype=td, device="mps")
            out = pool[:139]
            out.fill_(-23.0)
            source_args = [q, k, v, out, cu_q, cu_k, *q.stride(), *k.stride(), *v.stride(), *out.stride(), 2, 70]
            kept = [a for a in source_args if not (type(a) is int and a == 1)]
            assert len(kept) == declared
            launch(*kept, threads=(3 * 128, 3 * 2, 1), group_size=(128, 1, 1))
            torch.mps.synchronize()
            host = pool.cpu()
            assert (host[139] == -17.0).all(), case
            written.append(host[:139])
        assert written[0].numpy().tobytes() == written[1].numpy().tobytes(), case
        if case == "ordinary":
            # Every token of both heads belongs to a sequence, and the values are attention's.
            want = programs._ref_varlen(q.cpu(), k.cpu(), v.cpu(), cu_q.cpu(), cu_k.cpu(), 2, dim, 0.125, causal=causal)
            assert not (written[0] == -23.0).any()
            torch.testing.assert_close(written[0].float(), want.float(), rtol=0, atol=2e-2 if dtype == "fp16" else 1e-4)
