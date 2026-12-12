"""The unchanged upstream TriFast dQ and dbias kernels, whose bool mask rides the loop.

CPU only. Run with --noconftest (the root conftest probes Metal). Nothing here launches a
kernel or asks for a device: the TTGIR is parsed and lowered to source, and the dense attention
device check is answered "no" before every lowering.

Upstream TriFast passes the pair mask as a torch.bool tensor. Triton reads bool storage through
an i8 pointer: the kernel advances the !tt.ptr<i1> mask pointer as a loop argument and casts it to
!tt.ptr<i8> at the load, then compares the byte with zero. The same program with a uint8 mask
(the pointer is i8 from the start, no cast) already lowered through the backward makers; the bool
spelling was refused because the cast hid the carried pointer's initial address.

Each recovered kernel must be the shader the uint8 spelling of the same program gets, byte for
byte, and every edit of the source that changes the mask's address, its advance, its value or its
type must refuse, or lower to the shader of the edited program.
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
SHA256 = {
    "_bwd_q.ttgir": "9da2476e94e70e3533036afc9e6a60e17ec9a2edd0fd6582960d6f49ab2f9771",
    "_bwd_b.ttgir": "ae90d96760a535e6d8e3e28edecd5338237a2a07118a42c547e3d6359445442a",
}
# The shaders the uint8 spelling of each kernel lowered to before the bool spelling was admitted.
SHADER = {
    "q": "9d509675c8a7f308c699f87c99fe44885a46db2c86938e6e9c775640f29b5870",
    "b": "65c40039564badcb2ba40dff2089592c245ae5cd3b0489089fe48bd950caafdd",
}

SL = "#ttg.slice<{dim = 0, parent = #blocked}>"
P1 = f"tensor<32x!tt.ptr<i1>, {SL}>"
P8 = f"tensor<32x!tt.ptr<i8>, {SL}>"
I32 = f"tensor<32xi32, {SL}>"
I8 = f"tensor<32xi8, {SL}>"
I1 = f"tensor<32xi1, {SL}>"


@pytest.fixture(autouse=True)
def no_device(monkeypatch):
    monkeypatch.setattr(fragment_product, "_answer", False)
    had_metal = "Metal" in sys.modules
    yield
    assert had_metal or "Metal" not in sys.modules, "a lowering imported Metal"


def source(name):
    return (FIXTURES / f"_bwd_{name}.ttgir").read_text()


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


def test_the_fixtures_are_the_upstream_kernels():
    for name, expected in SHA256.items():
        text = (FIXTURES / name).read_text()
        assert digest(text) == expected, name
        assert "!tt.ptr<i1>" in text and " = tt.bitcast %mask_ptrs_" in text


@pytest.mark.parametrize("name,maker", [("q", "dQ + delta"), ("b", "dbias")])
def test_the_upstream_kernel_is_lowered_by_its_backward_maker(tmp_path, name, maker):
    shader, low, mod = lower(source(name), tmp_path)
    assert f"kernel void _bwd_{name}(" in shader
    assert f"backward {maker} " in shader
    assert low._flash_attention[0] == "flash_attention"
    assert digest(shader) == SHADER[name]
    assert msl_emitter.emit_msl(mod, {}, MetalOptions()) == shader
    # One byte per key, a key is masked when its byte is not zero, as Triton reads a bool.
    assert "device const uchar* Mask [[buffer(6)]]" in shader
    assert shader.count("tg_mask[kk] == 0") == 1
    if name == "q":
        # mask_ptr + (pid_h // H) * stride_maskh + pid_i * stride_maskm + k * stride_maskn,
        # k = start_k + arange(32): the carried pointer advances by 32 * stride_maskn.
        for line in (
            "const uint mask_sz = _bpk[21];",
            "const uint mask_sh = _bpk[22];",
            "const uint mask_sn = _bpk[23];",
            "uint mask_base = (z / _bpk[39])*mask_sz + h*mask_sh;",
            "tg_mask[i] = (krow < N_CTX) ? Mask[mask_base + krow*mask_sn] : (uchar)1;",
        ):
            assert line in shader, line
    else:
        # m_ptr + (pid_h // H) * stride_mh + i * stride_mm + k * stride_mn, i the loop count.
        for line in (
            "const uint mask_sz = _bpk[21];",
            "const uint mask_si = _bpk[22];",
            "const uint mask_sn = _bpk[23];",
            "uint mask_hbase = (z / _bpk[33])*mask_sz;",
            "tg_mask[i] = (krow < N_CTX) ? Mask[mask_hbase + ii*mask_si + krow*mask_sn] : (uchar)1;",
        ):
            assert line in shader, line


@pytest.mark.parametrize("name", ["q", "b"])
def test_the_bool_mask_gets_the_shader_of_the_uint8_mask(tmp_path, name):
    text = source(name)
    u8 = as_uint8(text)
    assert "tt.bitcast" not in u8 and "!tt.ptr<i1>" not in u8
    assert lower(text, tmp_path)[0] == lower(u8, tmp_path)[0]


# ---- edits of _bwd_q: the mask advances by stride_maskn * 32 per 32-key iteration ----
Q_ADV = "%mask_ptrs_180 = arith.muli %stride_maskn, %c32_i32 : i32"
Q_YIELD = "%dq_block_170, %mask_ptrs_182 :"
Q_CAST = f"%m_block = tt.bitcast %mask_ptrs_125 : {P1} -> {P8}"
Q_LOAD = f"%m_block_140 = tt.load %m_block, %mask_k_131 cacheModifier = cg : {P8}"
Q_CMP = f"%m_block_141 = arith.cmpi ne, %m_block_140, %cst_1 : {I8}"
Q_STEP = f"%mask_ptrs_182 = tt.addptr %mask_ptrs_125, %mask_ptrs_181 : {P1}, {I32}"


def q_two_carriers(text, second):
    """A second carried i1 pointer with the same initial address; the load reads it."""
    text = sub(text, "%dq_block:5 = scf.for", "%dq_block:6 = scf.for")
    text = sub(text, "%mask_ptrs_125 = %mask_ptrs_67)", "%mask_ptrs_125 = %mask_ptrs_67, %m2 = %mask_ptrs_67)")
    text = sub(text, f"{P1})  : i32 {{", f"{P1}, {P1})  : i32 {{")
    text = sub(text, Q_CAST, f"%m_block = tt.bitcast %m2 : {P1} -> {P8}")
    line = re.search(r"\n\s*scf\.yield [^\n]*", text).group(0)
    return text.replace(line, line.replace(Q_YIELD, f"%dq_block_170, %mask_ptrs_182, {second} :") + f", {P1}")


def q_swapped_carriers(text):
    text = sub(q_two_carriers(text, "%m2n"), Q_STEP, Q_STEP.replace("tt.addptr %mask_ptrs_125,", "tt.addptr %m2,"))
    return before(text, "scf.yield", f"%m2n = tt.addptr %mask_ptrs_125, %mask_ptrs_181 : {P1}, {I32}")


def q_preceding_loop(text):
    text = before(
        text,
        "%dq_block:5 = scf.for",
        f"%pre = scf.for %ii = %c0_i32 to %c32_i32 step %c32_i32 iter_args(%pp = %mask_ptrs_67) -> ({P1})  : i32 {{",
        f"  scf.yield %pp : {P1}",
        "}",
    )
    return sub(text, "%mask_ptrs_125 = %mask_ptrs_67)", "%mask_ptrs_125 = %pre)")


def q_cast_to_i16(text):
    p16, i16 = P8.replace("i8>", "i16>"), I8.replace("xi8", "xi16")
    text = consts(text, f"%z16 = arith.constant dense<0> : {i16}")
    text = sub(text, Q_CAST, f"%m_block = tt.bitcast %mask_ptrs_125 : {P1} -> {p16}")
    text = sub(text, Q_LOAD, Q_LOAD.replace(P8, p16))
    return sub(text, Q_CMP, f"%m_block_141 = arith.cmpi ne, %m_block_140, %z16 : {i16}")


ADDRESS = "Mask: the source load address is not the template's"
NO_STRIDE = "Mask: the source address has no stride argument"
STEP = "a loop-carried address that is not advanced by one fixed step per iteration"
LOOP = "a source loop that is not range"
UNRESOLVED = "the mask pointer could not be resolved"

Q_REFUSED = {
    "stalled advance": (lambda t: sub(t, Q_YIELD, "%dq_block_170, %mask_ptrs_125 :"), ADDRESS),
    "advance on the row axis": (lambda t: sub(t, Q_ADV, Q_ADV.replace("%stride_maskn,", "%stride_maskm,")), ADDRESS),
    "advance by half a block": (
        lambda t: sub(consts(t, "%c16_i32 = arith.constant 16 : i32"), Q_ADV, Q_ADV.replace("%c32_i32", "%c16_i32")),
        ADDRESS,
    ),
    "advance by another tensor's stride": (
        lambda t: sub(t, Q_ADV, Q_ADV.replace("%stride_maskn,", "%stride_kn,")),
        ADDRESS,
    ),
    "advance by the induction variable": (
        lambda t: sub(t, Q_ADV, "%mask_ptrs_180 = arith.muli %stride_maskn, %start_k : i32"),
        STEP,
    ),
    "two advances per iteration": (
        lambda t: before(
            sub(t, Q_YIELD, "%dq_block_170, %twice :"),
            "scf.yield",
            f"%twice = tt.addptr %mask_ptrs_182, %mask_ptrs_181 : {P1}, {I32}",
        ),
        STEP,
    ),
    "yield of the initial pointer": (lambda t: sub(t, Q_YIELD, "%dq_block_170, %mask_ptrs_67 :"), STEP),
    "advance of the initial pointer": (
        lambda t: sub(t, Q_STEP, Q_STEP.replace("tt.addptr %mask_ptrs_125,", "tt.addptr %mask_ptrs_67,")),
        STEP,
    ),
    "second carrier never advanced": (lambda t: q_two_carriers(t, "%m2"), ADDRESS),
    "carriers advanced from each other": (q_swapped_carriers, STEP),
    "loop step of two blocks": (
        lambda t: sub(
            consts(t, "%c64_i32 = arith.constant 64 : i32"),
            "to %N step %c32_i32 iter_args",
            "to %N step %c64_i32 iter_args",
        ),
        LOOP,
    ),
    "loop from the second block": (
        lambda t: sub(t, "scf.for %start_k = %c0_i32 to", "scf.for %start_k = %c32_i32 to"),
        LOOP,
    ),
    "initial pointer from an earlier loop": (q_preceding_loop, UNRESOLVED),
    "per-head address beside the divisor": (
        lambda t: sub(t, "arith.muli %mask_start_h, %stride_maskh", "arith.muli %pid_h, %stride_maskh"),
        NO_STRIDE,
    ),
    "batch divided by a constant": (
        lambda t: sub(t, "arith.divsi %pid_h, %H", "arith.divsi %pid_h, %c32_i32"),
        NO_STRIDE,
    ),
    "batch remainder": (lambda t: sub(t, "arith.divsi %pid_h, %H", "arith.remsi %pid_h, %H"), ADDRESS),
    "row from the wrong program id": (
        lambda t: sub(t, "arith.muli %pid_i, %stride_maskm", "arith.muli %pid_j, %stride_maskm"),
        NO_STRIDE,
    ),
    "column shifted by one key": (
        lambda t: sub(
            consts(t, f"%one_k = arith.constant dense<1> : {I32}"),
            "%mask_ptrs_65 = arith.muli %k_idxs_3, %mask_ptrs_64",
            f"%kshift = arith.addi %k_idxs_3, %one_k : {I32}\n    %mask_ptrs_65 = arith.muli %kshift, %mask_ptrs_64",
        ),
        ADDRESS,
    ),
    "mask == 0": (lambda t: sub(t, Q_CMP, Q_CMP.replace("cmpi ne", "cmpi eq")), "predicate"),
    "mask != 1": (
        lambda t: sub(consts(t, f"%one8 = arith.constant dense<1> : {I8}"), Q_CMP, Q_CMP.replace("%cst_1", "%one8")),
        "predicate",
    ),
    "low bit of the mask": (
        lambda t: sub(t, Q_CMP, f"%m_block_141 = arith.trunci %m_block_140 : {I8} to {I1}"),
        "predicate",
    ),
    "mask load guarded one key past the end": (
        lambda t: before(
            sub(t, Q_LOAD, Q_LOAD.replace("%mask_k_131 cacheModifier", "%mk_le cacheModifier")),
            Q_CAST,
            f"%mk_le = arith.cmpi sle, %mask_k_128, %mask_j_108 : {I32}",
        ),
        "key boundary",
    ),
    "int32 mask storage": (lambda t: sub(t, "!tt.ptr<i1>", "!tt.ptr<i32>", t.count("!tt.ptr<i1>")), UNRESOLVED),
    "int16 mask storage": (lambda t: sub(t, "!tt.ptr<i1>", "!tt.ptr<i16>", t.count("!tt.ptr<i1>")), UNRESOLVED),
    "cast to an i16 pointer": (q_cast_to_i16, UNRESOLVED),
    "a cast chain": (
        lambda t: sub(
            t,
            Q_CAST,
            f"%m_a = tt.bitcast %mask_ptrs_125 : {P1} -> {P8}\n      %m_b = tt.bitcast %m_a : {P8} -> {P1}\n"
            f"      %m_block = tt.bitcast %m_b : {P1} -> {P8}",
        ),
        UNRESOLVED,
    ),
    "pointer moved before the cast": (
        lambda t: sub(
            t,
            Q_CAST,
            f"%rb = tt.addptr %mask_ptrs_125, %mask_ptrs_65 : {P1}, {I32}\n      %m_block = tt.bitcast %rb : {P1} -> {P8}",
        ),
        UNRESOLVED,
    ),
    "store through the mask": (
        lambda t: before(t, "%k_block = tt.expand_dims", f"tt.store %m_block, %m_block_140, %mask_k_131 : {P8}"),
        "store",
    ),
}

# ---- edits of _bwd_b: the i loop steps by 1 and the mask advances by stride_mm ----
B_ADV = f"%mask_ptrs_147 = tt.splat %stride_mm : i32 -> {I32}"
B_YIELD = "%db_block_138, %mask_ptrs_148, %l_ptrs_146"
B_CAST = f"%m_block = tt.bitcast %mask_ptrs_96 : {P1} -> {P8}"
B_LOAD = f"%m_block_115 = tt.load %m_block, %mask_k_88 cacheModifier = cg : {P8}"

B_REFUSED = {
    "stalled advance": (lambda t: sub(t, B_YIELD, "%db_block_138, %mask_ptrs_96, %l_ptrs_146"), NO_STRIDE),
    "yield of the initial pointer": (lambda t: sub(t, B_YIELD, "%db_block_138, %mask_ptrs_61, %l_ptrs_146"), STEP),
    "loop step 2": (
        lambda t: sub(
            consts(t, "%c2_i32 = arith.constant 2 : i32"),
            "to %N step %c1_i32 iter_args",
            "to %N step %c2_i32 iter_args",
        ),
        LOOP,
    ),
    "per-head address beside the divisor": (
        lambda t: sub(t, "arith.muli %mask_start_h, %stride_mh", "arith.muli %pid_h, %stride_mh"),
        NO_STRIDE,
    ),
    "int32 mask storage": (lambda t: sub(t, "!tt.ptr<i1>", "!tt.ptr<i32>", t.count("!tt.ptr<i1>")), UNRESOLVED),
    "a cast chain": (
        lambda t: sub(
            t,
            B_CAST,
            f"%m_a = tt.bitcast %mask_ptrs_96 : {P1} -> {P8}\n      %m_b = tt.bitcast %m_a : {P8} -> {P1}\n"
            f"      %m_block = tt.bitcast %m_b : {P1} -> {P8}",
        ),
        UNRESOLVED,
    ),
}

REFUSED = [("q", k, *v) for k, v in Q_REFUSED.items()] + [("b", k, *v) for k, v in B_REFUSED.items()]


@pytest.mark.parametrize(
    "name,edit,reason", [(n, e, r) for n, _, e, r in REFUSED], ids=[f"{n}-{k}" for n, k, *_ in REFUSED]
)
def test_an_edit_that_changes_the_mask_refuses(tmp_path, name, edit, reason):
    text = edit(source(name))
    with pytest.raises(MetalNonRecoverableError, match=re.escape(reason)):
        lower(text, tmp_path)


# Edits the makers can replay: each lowers, to the shader of the edited program (the one its
# uint8 spelling gets) and, where the reads are the same, to the unchanged kernel's shader.
ACCEPTED = {
    ("q", "dead increment with another stride"): (
        lambda t: before(t, Q_ADV, f"%decoy = tt.addptr %mask_ptrs_125, %mask_ptrs_65 : {P1}, {I32}"),
        None,
    ),
    ("q", "second carrier advanced like the first"): (
        lambda t: before(q_two_carriers(t, "%m2n"), "scf.yield", f"%m2n = tt.addptr %m2, %mask_ptrs_181 : {P1}, {I32}"),
        None,
    ),
    ("q", "mask load with other = 1"): (
        lambda t: sub(
            consts(t, f"%one8 = arith.constant dense<1> : {I8}"),
            Q_LOAD,
            Q_LOAD.replace("%mask_k_131 cacheModifier", "%mask_k_131, %one8 cacheModifier"),
        ),
        None,
    ),
    ("q", "per-head mask"): (
        lambda t: sub(
            sub(t, "    %mask_start_h = arith.divsi %pid_h, %H : i32\n", ""),
            "arith.muli %mask_start_h,",
            "arith.muli %pid_h,",
        ),
        "uint mask_base = z*mask_sz + h*mask_sh;",
    ),
    ("q", "batch divided by N"): (
        lambda t: sub(t, "arith.divsi %pid_h, %H", "arith.divsi %pid_h, %N"),
        "uint mask_base = (z / _bpk[38])*mask_sz",
    ),
    ("q", "row and key strides exchanged, advance included"): (
        lambda t: sub(
            sub(
                sub(t, "arith.muli %pid_i, %stride_maskm", "arith.muli %pid_i, %stride_maskn"),
                "%mask_ptrs_64 = tt.splat %stride_maskn",
                "%mask_ptrs_64 = tt.splat %stride_maskm",
            ),
            Q_ADV,
            Q_ADV.replace("%stride_maskn,", "%stride_maskm,"),
        ),
        "const uint mask_sh = _bpk[23];\n    const uint mask_sn = _bpk[22];",
    ),
    ("b", "dead increment with another stride first"): (
        lambda t: before(
            t,
            B_ADV,
            f"%decoy_s = tt.splat %stride_mn : i32 -> {I32}",
            f"%decoy = tt.addptr %mask_ptrs_96, %decoy_s : {P1}, {I32}",
        ),
        None,
    ),
    ("b", "i advance by the key stride"): (
        lambda t: sub(t, B_ADV, B_ADV.replace("%stride_mm", "%stride_mn")),
        "const uint mask_si = _bpk[23];",
    ),
    ("b", "i advance by twice the row stride"): (
        lambda t: sub(
            consts(t, "%c2_i32 = arith.constant 2 : i32"),
            B_ADV,
            "%mm2 = arith.muli %stride_mm, %c2_i32 : i32\n      " + B_ADV.replace("%stride_mm", "%mm2"),
        ),
        "const uint mask_si = (_bpk[22] * 2u);",
    ),
    ("b", "mask load with other = 1"): (
        lambda t: sub(
            consts(t, f"%one8 = arith.constant dense<1> : {I8}"),
            B_LOAD,
            B_LOAD.replace("%mask_k_88 cacheModifier", "%mask_k_88, %one8 cacheModifier"),
        ),
        None,
    ),
}


@pytest.mark.parametrize("key", list(ACCEPTED), ids=[f"{n}-{k}" for n, k in ACCEPTED])
def test_an_edit_the_maker_replays_gets_the_edited_programs_shader(tmp_path, key):
    name = key[0]
    edit, expected = ACCEPTED[key]
    text = edit(source(name))
    shader = lower(text, tmp_path)[0]
    assert shader == lower(as_uint8(text), tmp_path)[0]
    if expected is None:
        assert digest(shader) == SHADER[name]
    else:
        assert digest(shader) != SHADER[name] and expected in shader


def test_the_jit_specialization_of_dbias_is_lowered(tmp_path):
    """What plain JIT hands the backend for upstream's dbias call (a unit stride folded, one
    warp): the delta row vector goes through a change of layout before it is expanded and
    broadcast. The broadcast proof follows the vector through that change to its load."""
    text = source("b_jit")
    assert "%dscores = ttg.convert_layout %delta :" in text and "tt.expand_dims %dscores " in text
    msl, low, _ = lower(text, tmp_path)
    assert low._flash_attention[0] == "flash_attention" and "kernel void _bwd_b(" in msl
    assert "device const uchar* Mask" in msl


def test_another_vector_broadcast_through_the_layout_change_refuses(tmp_path):
    # The denominator row vector has the delta's type; subtracting it instead is another program.
    text = sub(source("b_jit"), "%dscores = ttg.convert_layout %delta :", "%dscores = ttg.convert_layout %sm_denom :")
    # (Refused where the recognition looks for the delta pointer, before the broadcast proof.)
    with pytest.raises(MetalNonRecoverableError, match="delta"):
        lower(text, tmp_path)


# ---------------------------------------------------------------------------------------
# A sequence of one token. Triton folds the length, every unit stride and the one-iteration
# loop away: the mask's batch offset is ``program_id // H`` added to the pointer as it is.
# ---------------------------------------------------------------------------------------
N1_SHA256 = {
    "_bwd_q_n1.ttgir": "9f16b59e706c28c0320d53c7a613f34cf4f157450034436ee23449976f82b95e",
    "_bwd_b_n1.ttgir": "f7e83f92f70ddff505fa1f3141b59db118684a89712b8207ecd976396329f0c3",
}
N1_BATCH = "%mask_start_h = arith.divsi %pid_h, %H : i32"
N1_BASE = "%base_mask_ptr = tt.addptr %mask_ptr, %mask_start_h : !tt.ptr<i1>, i32"


def n1(name):
    text = (FIXTURES / f"_bwd_{name}_n1.ttgir").read_text()
    assert digest(text) == N1_SHA256[f"_bwd_{name}_n1.ttgir"]
    return text


def n1_outcome(text, tmp_path):
    try:
        return digest(lower(text, tmp_path)[0]), ""
    except MetalNonRecoverableError as error:
        return "refused", str(error)


def test_the_single_token_query_gradient_is_lowered_by_its_backward_maker(tmp_path):
    text = n1("q")
    assert "scf.for" not in text and "%N: i32" not in text and text.count(N1_BATCH) == 1 == text.count(N1_BASE)
    shader, low, _ = lower(text, tmp_path)
    assert "kernel void _bwd_q(" in shader and "backward dQ + delta " in shader
    assert low._flash_attention[0] == "flash_attention"
    spelled, _, _ = lower(as_uint8(text), tmp_path)
    assert spelled == shader


def test_the_single_token_bias_gradient_is_refused_by_name(tmp_path):
    result, why = n1_outcome(n1("b"), tmp_path)
    assert result == "refused"
    assert "Biased-FA backward (b)" in why and "a sequence of one token" in why
    assert n1_outcome(as_uint8(n1("b")), tmp_path)[0] == "refused"


N1_EDITS = {
    # the mask is shared by the heads of one batch entry: program_id(z) // H, nothing else
    "batch from the row program id": lambda t: sub(t, N1_BATCH, N1_BATCH.replace("%pid_h, %H", "%pid_i, %H")),
    "batch remainder": lambda t: sub(t, N1_BATCH, N1_BATCH.replace("arith.divsi", "arith.remsi")),
    "batch divided by a constant": lambda t: sub(t, N1_BATCH, N1_BATCH.replace("%pid_h, %H", "%pid_h, %c32_i32")),
    "batch not divided": lambda t: sub(t, N1_BASE, N1_BASE.replace("%mask_start_h", "%pid_h")),
    "batch offset doubled": lambda t: sub(
        t,
        N1_BASE,
        "%twice_h = arith.addi %mask_start_h, %mask_start_h : i32\n    "
        + N1_BASE.replace("%mask_start_h :", "%twice_h :"),
    ),
    "row from the batch program id": lambda t: sub(
        t,
        "%mask_ptrs = tt.addptr %base_mask_ptr, %pid_i : !tt.ptr<i1>, i32",
        "%mask_ptrs = tt.addptr %base_mask_ptr, %pid_h : !tt.ptr<i1>, i32",
    ),
}


@pytest.mark.parametrize("name", sorted(N1_EDITS))
def test_an_edited_single_token_mask_address_is_refused(tmp_path, name):
    text = N1_EDITS[name](n1("q"))
    as_bool, why = n1_outcome(text, tmp_path)
    as_bytes, _ = n1_outcome(as_uint8(text), tmp_path)
    assert as_bool == as_bytes == "refused", (name, as_bool, as_bytes, why)
