"""The unchanged upstream TriFast forward kernel, whose bool mask rides the key loop.

CPU only. Run with --noconftest (the root conftest probes Metal). Nothing here launches a
kernel or asks for a device: the TTGIR is parsed and lowered to source, and the dense attention
device check is answered "no" before every lowering.

Upstream passes the pair mask as a torch.bool tensor. The forward kernel advances the
!tt.ptr<i1> mask pointer as a loop argument and casts it to !tt.ptr<i8> at the load, then
compares the byte with zero. The same program with a uint8 mask (an i8 pointer from the
start, no cast) already lowered through the biased forward makers. The bool spelling was
refused three times over: the detector could not see the carried pointer behind the cast,
the effect proof has no tt.bitcast in its vocabulary, and the address proof stopped at the
cast. Each now reads through exactly one cast: the body's only one, from an i1 pointer to
an i8 pointer, used once, as the address of one load.

So each upstream kernel must lower to the shader its uint8 spelling lowered to before, byte
for byte. And the cast must admit nothing else: every edit below is applied to the bool
kernel and to its uint8 spelling, and the two must come out the same (the same refusal, or
the same shader, which must then differ from the unedited kernel's), with the edits that
only a cast can express refused outright.
"""

import hashlib
import re
import sys
from pathlib import Path

import pytest
from triton._C.libtriton import ir

import triton_msl.backend._fragment_product as fragment_product
from triton_msl.backend.compiler import MetalOptions
from triton_msl.codegen import mlir_walker, msl_emitter
from triton_msl.codegen.generic_lowerer import GenericLowerer
from triton_msl.errors import MetalNonRecoverableError

FIXTURES = Path(__file__).parent / "fixtures/trifast_upstream"
# file -> (sha256 of the fixture, sha256 of the shader its uint8 spelling lowered to before
# the bool spelling was admitted, a line of that shader)
KERNELS = {
    "_fwd_2zx5cq75.ttgir": (
        "45029539cd4d2168816d5f905c9f36acf4f88c264151f98266455c1b673ab31e",
        "2e6340cf93d33f6daa63f6b9b01a23a45da353f5b5d4d8d28d28507f48c150e2",
        "#include <metal_simdgroup_matrix>",
    ),
    "_fwd_vvftn7a4.ttgir": (
        "e3eb58629a1e55326aa45f9553df322f6c6750b5b1c9c4a4a554131c7973439c",
        "5b53d2b981363a456ff91b81db7716e811d186fc18f38c41947592408888544b",
        "using namespace metal;",
    ),
}
UPSTREAM = "_fwd_2zx5cq75.ttgir"

SL = "#ttg.slice<{dim = 0, parent = #blocked}>"
P1 = f"tensor<32x!tt.ptr<i1>, {SL}>"
P8 = f"tensor<32x!tt.ptr<i8>, {SL}>"
I32 = f"tensor<32xi32, {SL}>"
I8 = f"tensor<32xi8, {SL}>"
I1 = f"tensor<32xi1, {SL}>"

CAST = f"%m_block = tt.bitcast %mask_ptrs_93 : {P1} -> {P8}"
LOAD = f"%m_block_115 = tt.load %m_block, %mask_k_103 cacheModifier = cg : {P8}"
CMP = f"%m_block_116 = arith.cmpi ne, %m_block_115, %cst_0 : {I8}"
STEP = f"%mask_ptrs_150 = tt.addptr %mask_ptrs_93, %cst_2 : {P1}, {I32}"
CARRIED = "%mask_ptrs_93 = %mask_ptrs_58,"
YIELD = "%b_ptrs_149, %mask_ptrs_150, %v_ptrs_148 :"


@pytest.fixture(autouse=True)
def no_device(monkeypatch):
    monkeypatch.setattr(fragment_product, "_answer", False)
    had_metal = "Metal" in sys.modules
    yield
    assert had_metal or "Metal" not in sys.modules, "a lowering imported Metal"


def lower(text, tmp_path):
    path = tmp_path / "kernel.ttgir"
    path.write_text(text)
    ctx = ir.context()
    ir.load_dialects(ctx)
    mod = ir.parse_mlir_module(str(path), ctx)
    mod.context = ctx
    opts = MetalOptions()
    low = GenericLowerer(mlir_walker.walk_ttgir(mod, opts), opts)
    return low.lower(), low, mod


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def as_uint8(text):
    """The same program with uint8 mask storage: every i1 pointer is an i8 pointer and the
    casts that become i8 -> i8 are dropped (their uses read the cast's operand)."""
    text = text.replace("!tt.ptr<i1>", "!tt.ptr<i8>")
    cast = re.compile(r"\n\s*(%\w+) = tt\.bitcast (%\w+) : ([^\n]+?) -> ([^\n]+?)\n")
    while True:
        same = [m for m in cast.finditer(text) if m.group(3) == m.group(4)]
        if not same:
            return text
        m = same[0]
        text = text[: m.start()] + "\n" + text[m.end() :]
        text = re.sub(re.escape(m.group(1)) + r"\b", m.group(2), text)


def sub(text, old, new, count=1):
    assert text.count(old) == count, (old, text.count(old))
    return text.replace(old, new)


def consts(text, *lines):
    anchor = "    %c32_i32 = arith.constant 32 : i32\n"
    return sub(text, anchor, anchor + "".join(f"    {line}\n" for line in lines))


def before(text, anchor, *lines):
    i = text.index(anchor)
    j = text.rindex("\n", 0, i) + 1
    return text[:j] + "".join(f"{text[j:i]}{line}\n" for line in lines) + text[j:]


def outcome(text, tmp_path):
    """The shader's digest, or the word "refused" (with the reason)."""
    try:
        return digest(lower(text, tmp_path)[0]), None
    except MetalNonRecoverableError as error:
        return "refused", str(error)


def test_the_fixtures_are_the_upstream_kernels():
    for name, (expected, _, _) in KERNELS.items():
        text = (FIXTURES / name).read_text()
        assert digest(text) == expected, name
        assert text.count("!tt.ptr<i1>") == 10 and text.count(" = tt.bitcast %mask_ptrs_") == 1
        assert "loc(" not in text and "#loc" not in text
    upstream = (FIXTURES / UPSTREAM).read_text()
    for line in (CAST, LOAD, CMP, STEP, CARRIED, YIELD):
        assert upstream.count(line) == 1, line


@pytest.mark.parametrize("name", sorted(KERNELS))
def test_the_upstream_forward_lowers_to_the_shader_of_its_uint8_spelling(tmp_path, name):
    _, expected, route_line = KERNELS[name]
    text = (FIXTURES / name).read_text()
    shader, low, mod = lower(text, tmp_path)
    assert "kernel void _fwd(" in shader and route_line in shader
    assert digest(shader) == expected
    assert low._flash_attention[0] == "flash_attention"
    assert msl_emitter.emit_msl(mod, {}, MetalOptions()) == shader
    spelled, _, _ = lower(as_uint8(text), tmp_path)
    assert spelled == shader
    # One byte a key: a key is masked when its byte is not zero, as Triton reads a bool.
    assert re.search(r"device const uchar\* Mask \[\[buffer\(\d+\)\]\]", shader)


def test_the_cast_helper_admits_only_the_one_load_address(tmp_path):
    def cast_of(text):
        path = tmp_path / "c.ttgir"
        path.write_text(text)
        ctx = ir.context()
        ir.load_dialects(ctx)
        mod = ir.parse_mlir_module(str(path), ctx)
        mod.context = ctx
        opts = MetalOptions()
        graph = mlir_walker.walk_ttgir(mod, opts)

        def walk(ops):
            for op in ops:
                yield op
                yield from walk(getattr(op, "region_ops", None) or [])
                yield from walk(getattr(op, "else_ops", None) or [])

        return GenericLowerer._fa_bool_mask_cast(list(walk(graph.ops)))

    upstream = (FIXTURES / UPSTREAM).read_text()
    found = cast_of(upstream)
    assert found is not None and found.op == "tt.bitcast"
    assert cast_of(as_uint8(upstream)) is None
    for name, (edit, _) in CAST_ONLY.items():
        assert cast_of(edit(upstream)) is None, name


def cast_to_i16(text):
    p16, i16 = P8.replace("i8>", "i16>"), I8.replace("xi8", "xi16")
    text = consts(text, f"%z16 = arith.constant dense<0> : {i16}")
    text = sub(text, CAST, f"%m_block = tt.bitcast %mask_ptrs_93 : {P1} -> {p16}")
    text = sub(text, LOAD, LOAD.replace(P8, p16))
    return sub(text, CMP, f"%m_block_116 = arith.cmpi ne, %m_block_115, %z16 : {i16}")


# Edits only a cast can express. Each must refuse, and the helper must not recognize it.
CAST_ONLY = {
    "a second cast, unused": (
        lambda t: before(t, CAST, f"%m_other = tt.bitcast %mask_ptrs_93 : {P1} -> {P8}"),
        "tt.bitcast",
    ),
    "a cast chain": (
        lambda t: sub(
            t,
            CAST,
            f"%m_a = tt.bitcast %mask_ptrs_93 : {P1} -> {P8}\n      %m_b = tt.bitcast %m_a : {P8} -> {P1}\n"
            f"      %m_block = tt.bitcast %m_b : {P1} -> {P8}",
        ),
        "",
    ),
    "the cast's result loaded twice": (
        lambda t: before(t, CMP, f"%m_twice = tt.load %m_block, %mask_k_103 cacheModifier = cg : {P8}"),
        "",
    ),
    "a store through the cast": (lambda t: before(t, CMP, f"tt.store %m_block, %m_block_115 : {P8}"), ""),
    "cast to an i16 pointer": (cast_to_i16, ""),
    "the cast's result advanced, not the pointer": (
        lambda t: sub(
            sub(t, CAST, CAST + f"\n      %m_moved = tt.addptr %m_block, %cst_2 : {P8}, {I32}"),
            LOAD,
            LOAD.replace("tt.load %m_block,", "tt.load %m_moved,"),
        ),
        "",
    ),
    "int16 mask storage": (lambda t: sub(t, "!tt.ptr<i1>", "!tt.ptr<i16>", t.count("!tt.ptr<i1>")), ""),
    "int32 mask storage": (lambda t: sub(t, "!tt.ptr<i1>", "!tt.ptr<i32>", t.count("!tt.ptr<i1>")), ""),
}


@pytest.mark.parametrize("name", sorted(CAST_ONLY))
def test_an_edit_only_a_cast_can_express_is_refused(tmp_path, name):
    edit, reason = CAST_ONLY[name]
    try:
        text = edit((FIXTURES / UPSTREAM).read_text())
        result, why = outcome(text, tmp_path)
    except RuntimeError as error:  # the edited text is not a program Triton's parser accepts
        pytest.skip(f"not a program: {str(error)[:120]}")
    assert result == "refused", name
    assert reason in why, why


# Edits with a uint8 spelling. The bool kernel must come out as its uint8 spelling does.
SHARED = {
    "the cast reads the initial pointer": (
        lambda t: sub(t, CAST, CAST.replace("%mask_ptrs_93", "%mask_ptrs_58")),
        "refused",
    ),
    "stalled advance": (lambda t: sub(t, YIELD, "%b_ptrs_149, %mask_ptrs_93, %v_ptrs_148 :"), "refused"),
    "yield of the initial pointer": (lambda t: sub(t, YIELD, "%b_ptrs_149, %mask_ptrs_58, %v_ptrs_148 :"), "refused"),
    "advance of the initial pointer": (
        lambda t: sub(t, STEP, STEP.replace("tt.addptr %mask_ptrs_93,", "tt.addptr %mask_ptrs_58,")),
        "refused",
    ),
    "advance by half a block": (
        lambda t: sub(consts(t, f"%c16s = arith.constant dense<16> : {I32}"), STEP, STEP.replace("%cst_2", "%c16s")),
        "refused",
    ),
    "two advances per iteration": (
        lambda t: before(
            sub(t, YIELD, "%b_ptrs_149, %twice, %v_ptrs_148 :"),
            "scf.yield %block_max_126",
            f"%twice = tt.addptr %mask_ptrs_150, %cst_2 : {P1}, {I32}",
        ),
        "refused",
    ),
    "column shifted by one key": (
        lambda t: sub(
            consts(t, f"%one_k = arith.constant dense<1> : {I32}"),
            f"%mask_ptrs_58 = tt.addptr %mask_ptrs_57, %k_idxs_5 : {P1}, {I32}",
            f"%kshift = arith.addi %k_idxs_5, %one_k : {I32}\n"
            f"    %mask_ptrs_58 = tt.addptr %mask_ptrs_57, %kshift : {P1}, {I32}",
        ),
        "refused",
    ),
    "pointer moved before the load": (
        lambda t: sub(
            consts(t, f"%one_k = arith.constant dense<1> : {I32}"),
            CAST,
            f"%m_shift = tt.addptr %mask_ptrs_93, %one_k : {P1}, {I32}\n      "
            + CAST.replace("%mask_ptrs_93", "%m_shift"),
        ),
        "refused",
    ),
    "row from the wrong program id": (
        lambda t: sub(t, "arith.muli %pid_i, %stride_maskm", "arith.muli %pid_j, %stride_maskm"),
        "refused",
    ),
    "batch from the wrong program id": (
        lambda t: sub(t, "arith.muli %pid_h, %stride_maskh", "arith.muli %pid_j, %stride_maskh"),
        "refused",
    ),
    "loop step of two blocks": (
        lambda t: sub(
            consts(t, "%c64_i32 = arith.constant 64 : i32"),
            "to %N step %c32_i32 iter_args",
            "to %N step %c64_i32 iter_args",
        ),
        "refused",
    ),
    "loop from the second block": (
        lambda t: sub(t, "scf.for %start_k = %c0_i32 to", "scf.for %start_k = %c32_i32 to"),
        "refused",
    ),
    "mask == 0": (lambda t: sub(t, CMP, CMP.replace("cmpi ne", "cmpi eq")), "refused"),
    "mask != 1": (
        lambda t: sub(consts(t, f"%one8 = arith.constant dense<1> : {I8}"), CMP, CMP.replace("%cst_0", "%one8")),
        "refused",
    ),
    "low bit of the mask": (
        lambda t: sub(t, CMP, f"%m_block_116 = arith.trunci %m_block_115 : {I8} to {I1}"),
        "refused",
    ),
    # The bytes this reads past the last key are dead: the score of a key past the end is the
    # sentinel whatever its mask byte (the select on the row-and-key boundary below it). The
    # uint8 spelling already lowered to the unedited kernel's shader, and so does the bool one.
    "mask load not guarded by the key boundary": (
        lambda t: sub(t, LOAD, LOAD.replace(", %mask_k_103 cacheModifier", " cacheModifier")),
        "same",
    ),
    "mask applied to the wrong select arm": (
        lambda t: sub(
            t,
            "%scores_124 = arith.select %scores_123, %scores_122, %scores_120 :",
            "%scores_124 = arith.select %scores_123, %scores_120, %scores_122 :",
        ),
        "refused",
    ),
    "mask never applied": (
        lambda t: sub(
            t,
            "%scores_125 = arith.select %b_block, %scores_124, %scores_122 :",
            "%scores_125 = arith.select %b_block, %scores_120, %scores_122 :",
        ),
        "any",
    ),
    "a second store of the output": (
        lambda t: before(
            t, "tt.store %lse_ptrs_54", "tt.store %o_ptrs_66, %0, %q_block_77 : tensor<32x32x!tt.ptr<f32>, #blocked1>"
        ),
        "refused",
    ),
}


@pytest.mark.parametrize("name", sorted(SHARED))
def test_an_edited_bool_kernel_comes_out_as_its_uint8_spelling_does(tmp_path, name):
    edit, expected = SHARED[name]
    upstream = (FIXTURES / UPSTREAM).read_text()
    text = edit(upstream)
    assert text != upstream
    try:
        as_bool, why_bool = outcome(text, tmp_path)
        as_bytes, why_bytes = outcome(as_uint8(text), tmp_path)
    except RuntimeError as error:  # the edited text is not a program Triton's parser accepts
        pytest.skip(f"not a program: {str(error)[:120]}")
    assert as_bool == as_bytes, (why_bool, why_bytes)
    if expected == "refused":
        assert as_bool == "refused", name
    elif expected == "same":
        assert as_bool == KERNELS[UPSTREAM][1], name
    else:
        # Refused, or lowered as the edited program: never the unedited kernel's shader.
        assert as_bool != KERNELS[UPSTREAM][1], name
