"""The MLA route may read its four Q/K tensors where they are, and only then.

The MLA replacement kernel takes one Q and one K of ``nope + rope`` columns, so every launch
concatenated Q-nope with Q-rope and K-nope with K-rope first. The direct-input kernel is the
same kernel with three reads moved: it binds the four source tensors and picks the tensor by
column. It is published beside the concatenating kernel in the sealed descriptor, and a
launch uses it only when nothing but the two copies would differ. These tests pin:

* the direct text is the concatenating text with exactly those reads moved;
* on a device both texts write the same bytes, over padded and offset views, tails, and
  values that are not finite;
* the dispatcher binds the direct kernel's own argument layout, and keeps concatenating for
  every condition the direct kernel was not shown to cover;
* through the public launcher the two paths write the same bytes, see later writes to the
  inputs, and refuse the same overlapping output.
"""

import importlib.util
import math
import pathlib

import numpy as np
import pytest

try:
    import torch
    import torch.nn.functional as F

    import triton_msl.autotuning._fa_dispatch as fa_dispatch
    from triton_msl.autotuning._fa_dispatch import _dispatch_mla
    from triton_msl.codegen._msl_templates import make_flash_attention_kernel_simdgroup
    from triton_msl.errors import MetalNonRecoverableError

    HAS = True
    HAS_GPU = torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")
except ImportError:
    HAS = False
    HAS_GPU = False

requires = pytest.mark.skipif(not HAS, reason="triton_msl needed")
requires_gpu = pytest.mark.skipif(not HAS_GPU, reason="Metal GPU needed")
D = "mps"
Z, H, N, DN, DR, DV = 1, 2, 64, 128, 64, 128
_MAKER = dict(head_dim=192, v_head_dim=128, out_dtype="fp16", kernel_name="_mla_value_path", scale=0.0721687824)


def _moved(text):
    """The concatenating kernel text with its three Q/K reads moved to the four tensors."""

    def sub(old, new):
        nonlocal text
        assert text.count(old) == 1, old
        text = text.replace(old, new)

    for x in "qk":
        sub(f"constant uint& arg_{x}_sk [[", f"device const half* {x.upper()}R [[")
        sub(f"= arg_{x}_sk;", "= 1u;")
    names = "qr_sz qr_sh qr_sm kr_sz kr_sh kr_sn".split()
    sub(
        "    uint3 pid3",
        "".join(f"    constant uint& {k} [[buffer({i})]],\n" for i, k in enumerate(names, 23)) + "    uint3 pid3",
    )
    sub("    uint q_base =", "    uint qr_base=z*qr_sz+h*qr_sh, kr_base=z*kr_sz+h*kr_sh;\n    uint q_base =")
    sub(
        "Q[q_base + qr*q_sm + (i%D)*q_sk]",
        "((i%D)<128u ? Q[q_base+qr*q_sm+(i%D)] : QR[qr_base+qr*qr_sm+(i%D-128u)])",
    )
    full = "simdgroup_load(kf, K + k_base + (kv_start + sgitg*8u)*k_sn + kc*k_sk, k_sn, 0, true);"
    sub(
        full,
        "if (kc<128u) "
        + full
        + "\n            else simdgroup_load(kf, KR + kr_base + (kv_start + sgitg*8u)*kr_sn + (kc-128u), kr_sn, 0, true);",
    )
    sub(
        "K[k_base + kvr*k_sn + (kc+cc)*k_sk]",
        "(kc<128u ? K[k_base+kvr*k_sn+kc+cc] : KR[kr_base+kvr*kr_sn+(kc-128u)+cc])",
    )
    return text


@requires
@pytest.mark.parametrize("register_rescale", [False, True])
@pytest.mark.parametrize("source_block_ends", [None, 32, 64])
@pytest.mark.parametrize("causal", [False, True])
def test_the_direct_text_is_the_concatenating_text_with_three_reads_moved(register_rescale, source_block_ends, causal):
    extra = dict(register_rescale=register_rescale, source_block_ends=source_block_ends, causal=causal)
    if source_block_ends is not None:
        extra["source_causal_stop"] = False
    base = make_flash_attention_kernel_simdgroup(**_MAKER, **extra)
    direct = make_flash_attention_kernel_simdgroup(**_MAKER, split_qk=128, **extra)
    assert direct == _moved(base)
    assert direct.count("[[buffer(") == 29 and base.count("[[buffer(") == 23
    assert "arg_q_sk" not in direct and "arg_k_sk" not in direct


@requires
@pytest.mark.parametrize(
    "bad",
    [
        dict(split_qk=0),
        dict(split_qk=192),
        dict(split_qk=100),
        dict(split_qk=True),
        dict(split_qk=128.0),
        dict(split_qk=128, fragment_lowering="fused"),
        dict(split_qk=128, arg_decls=["    device const half* Q [[buffer(0)]]"], bindings={}),
    ],
)
def test_the_maker_refuses_a_split_it_cannot_address(bad):
    if bad.get("fragment_lowering") == "fused":
        from triton_msl.codegen import _msl_templates

        modes = [m for m in ("fused", "expanded", "on") if _accepts_fragment_mode(_msl_templates, m)]
        if not modes:
            pytest.skip("no fused fragment mode in this build")
        bad = dict(bad, fragment_lowering=modes[0])
    with pytest.raises((ValueError, KeyError)):
        make_flash_attention_kernel_simdgroup(**_MAKER, **bad)


def _accepts_fragment_mode(templates, mode):
    try:
        templates._fa_fragment_mode(mode)
    except Exception:
        return False
    return mode != "off"


# ------------------------------------------------------------------ the two texts on a device
def _views(arrays, pad, offset):
    """Each array as a view into a wider parent: padded pitch (different per tensor), an offset."""
    views, parents = [], []
    for i, a in enumerate(arrays):
        width = a.shape[-1] + pad * (i + 1)
        flat = np.full(offset * (i + 1) + a.shape[0] * a.shape[1] * a.shape[2] * width, -37, dtype=a.dtype)
        body = flat[offset * (i + 1) :].reshape(*a.shape[:3], width)
        body[..., : a.shape[-1]] = a
        parent = torch.from_numpy(flat).to(D)
        parents.append((parent, flat.copy()))
        views.append(parent[offset * (i + 1) :].view(*a.shape[:3], width)[..., : a.shape[-1]])
    return views, parents


def _values(kind, n, seed):
    rng = np.random.default_rng(seed)
    qn, qr, kn, kr, v = (rng.standard_normal((2, 2, n, d)).astype(np.float16) for d in (DN, DR, DN, DR, DV))
    if kind == "qnan":
        qn[0, 0, 0, 0] = np.nan
        qr[1, 1, n - 1, 63] = np.nan
    if kind == "inf":
        kr[0, 1, n // 2, 5] = np.inf
        kn[1, 0, 0, 127] = -np.inf
    if kind == "vnonfinite":
        v[0, 0, n - 1, :3] = [np.inf, -np.inf, np.nan]
    if kind == "signedzero":
        qr[...] = 0
        qr.view(np.uint16)[..., ::2] = 0x8000
        kr.view(np.uint16)[...] = 0x8000
    if kind == "subnormal":
        qr.view(np.uint16)[...] = np.tile(np.array([1, 0x8001, 0x3FF, 0x83FF], dtype=np.uint16), 16)
    if kind == "rope-only":
        qn[...] = 0
        kn[...] = 0
    if kind == "nope-only":
        qr[...] = 0
        kr[...] = 0
    return qn, qr, kn, kr, v


@requires_gpu
@pytest.mark.parametrize("register_rescale", [False, True])
@pytest.mark.parametrize("n", [1, 17, 32, 64, 65, 96, 129])
@pytest.mark.parametrize(
    "kind", ["finite", "qnan", "inf", "vnonfinite", "signedzero", "subnormal", "rope-only", "nope-only"]
)
def test_both_texts_write_the_same_bytes(register_rescale, n, kind):
    texts = [
        make_flash_attention_kernel_simdgroup(**_MAKER, register_rescale=register_rescale),
        make_flash_attention_kernel_simdgroup(**_MAKER, register_rescale=register_rescale, split_qk=128),
    ]
    arrays = _values(kind, n, 1000 + n)
    (qn, qr, kn, kr, v), parents = _views(arrays, pad=3, offset=5)
    z, h = arrays[0].shape[:2]
    launch = dict(threads=(((n + 31) // 32) * 256, z * h, 1), group_size=(256, 1, 1))
    written = []
    for which, text in enumerate(texts):
        library = torch.mps.compile_shader(text)
        backing = torch.full((z * h * n * DV + 64,), -37.0, dtype=torch.float16, device=D)
        out = backing[:-64].view(z, h, n, DV)
        if which == 0:
            q = torch.cat([qn, qr], dim=-1).contiguous()
            k = torch.cat([kn, kr], dim=-1).contiguous()
            args = [q, k, v, out, *q.stride(), *k.stride(), *v.stride(), *out.stride(), z, h, n]
        else:
            args = [qn, kn, v, out, *qn.stride()[:3], qr, *kn.stride()[:3], kr, *v.stride(), *out.stride(), z, h, n]
            args += [*qr.stride()[:3], *kr.stride()[:3]]
        library._mla_value_path(*args, **launch)
        torch.mps.synchronize()
        assert bool((backing[-64:] == -37).all()), "wrote past the output"
        assert not bool((out == -37).all(dim=-1).any()), "left a poisoned row"
        written.append(out.cpu().numpy().copy())
    assert np.array_equal(written[0].view(np.uint16), written[1].view(np.uint16)), "including NaN payloads"
    for parent, original in parents:
        assert np.array_equal(parent.cpu().numpy().view(np.uint16), original.view(np.uint16)), "an input changed"
    if kind == "finite":
        q, k = (np.concatenate(arrays[i : i + 2], axis=-1).astype(np.float64) for i in (0, 2))
        s = (q @ k.swapaxes(-1, -2)) / math.sqrt(192.0)
        p = np.exp(s - s.max(axis=-1, keepdims=True))
        expected = (p / p.sum(axis=-1, keepdims=True)) @ arrays[4].astype(np.float64)
        assert np.abs(written[1].astype(np.float64) - expected).max() < 5e-2


# ------------------------------------------------------------------ the dispatcher's choice (fake rt)
BASE_MSL = "#include <metal_stdlib>\n// mla"
DIRECT_MSL = "#include <metal_stdlib>\n// mla direct"


class _FakeRT:
    def __init__(self, fail=()):
        self.calls, self.unsupported, self.asked, self.fail = [], set(), [], set(fail)

    def is_unsupported(self, msl):
        return msl in self.unsupported

    def mark_unsupported(self, msl):
        self.unsupported.add(msl)

    def get_library(self, msl):
        self.asked.append(msl)
        if msl in self.fail:
            raise RuntimeError("no such library")
        return ("lib", msl)

    def dispatch(self, lib, name, kargs, *, threads, group_size):
        self.calls.append((lib, name, threads, group_size, kargs))


def _desc(direct=("mla_direct_inputs_v1", DIRECT_MSL, 128), dims=(DN, DR, DV), inner="c1", elems=("f16",) * 6):
    strides = {
        "q": (6, 7, 8, inner if inner == "c1" else 9),
        "q_rope": (10, 11, 12, "c1"),
        "k": (14, 15, 16, "c1"),
        "k_rope": (18, 19, 20, "c1"),
        "v": (22, 23, 24, "c1"),
        "out": (26, 27, 28, "c1"),
    }
    head = ("mla", BASE_MSL, "mla_kernel", 256, 0, 1, 2, 3, 4, 5, 30, 31, 32, 32, dims, strides, elems)
    return head if direct is ... else (*head, direct)


def _kargs(over=None, dims=(DN, DR, DN, DR, DV, DV)):
    ts = [torch.randn(Z, H, N, d, device=D, dtype=torch.float16) for d in dims]
    strides = []
    for x in ts:
        strides += [x.stride(0), x.stride(1), x.stride(2), 1]
    k = ts + strides + [Z, H, N]
    for i, v in (over or {}).items():
        k[i] = v
    return k


def _concatenated(rt):
    (lib, _name, _threads, _group, bufs) = rt.calls[-1]
    return lib == ("lib", BASE_MSL) and len(bufs) == 23 and bufs[0].shape[-1] == DN + DR and bufs[0].is_contiguous()


@requires_gpu
def test_a_direct_launch_binds_the_four_tensors_in_the_kernels_own_order():
    rt, kargs = _FakeRT(), _kargs()
    assert _dispatch_mla(rt, _desc(), kargs, grid=(2, Z * H, 1)) is True
    lib, name, threads, group, bufs = rt.calls[0]
    assert lib == ("lib", DIRECT_MSL) and name == "mla_kernel" and rt.asked == [DIRECT_MSL]
    assert threads == (2 * 256, Z * H, 1) and group == (256, 1, 1)
    qn, qr, kn, kr, v, out = kargs[:6]
    assert len(bufs) == 29
    assert bufs[0] is qn and bufs[1] is kn and bufs[2] is v and bufs[3] is out
    assert bufs[4:7] == kargs[6:9] and bufs[7] is qr
    assert bufs[8:11] == kargs[14:17] and bufs[11] is kr
    assert bufs[12:16] == [*kargs[22:25], 1] and bufs[16:20] == [*kargs[26:29], 1]
    assert bufs[20:23] == [Z, H, N]
    assert bufs[23:26] == kargs[10:13] and bufs[26:29] == kargs[18:21]


class _Tensor(torch.Tensor if HAS else object):
    pass


@requires_gpu
@pytest.mark.parametrize(
    "case",
    [
        "flag-off",
        "flag-truthy-not-true",
        "builtin-len-replaced",
        "no-direct-entry",
        "direct-none",
        "wrong-tag",
        "wrong-split",
        "text-not-a-string",
        "extra-field",
        "marked-unsupported",
        "library-fails",
        "inner-stride-2",
        "stride-over-32-bits",
        "tensor-subclass",
        "function-mode",
        "dispatch-mode",
        "replaced-cat",
        "replaced-contiguous",
    ],
)
def test_every_other_launch_concatenates_as_before(case, monkeypatch):
    rt, desc, kargs = _FakeRT(), _desc(), _kargs()
    mode = None
    if case == "flag-off":
        monkeypatch.setattr(fa_dispatch, "_MLA_DIRECT_INPUTS", False)
    elif case == "flag-truthy-not-true":
        monkeypatch.setattr(fa_dispatch, "_MLA_DIRECT_INPUTS", 1)
    elif case == "builtin-len-replaced":
        monkeypatch.setattr(fa_dispatch, "len", lambda value: len(value), raising=False)
    elif case == "no-direct-entry":
        desc = _desc(direct=...)
    elif case == "direct-none":
        desc = _desc(direct=None)
    elif case == "wrong-tag":
        desc = _desc(direct=("mla_direct_inputs_v2", DIRECT_MSL, 128))
    elif case == "wrong-split":
        desc = _desc(direct=("mla_direct_inputs_v1", DIRECT_MSL, 64))
    elif case == "text-not-a-string":
        desc = _desc(direct=("mla_direct_inputs_v1", None, 128))
    elif case == "extra-field":
        desc = _desc(direct=("mla_direct_inputs_v1", DIRECT_MSL, 128, 0))
    elif case == "marked-unsupported":
        rt.mark_unsupported(DIRECT_MSL)
    elif case == "library-fails":
        rt = _FakeRT(fail=[DIRECT_MSL])
    elif case == "inner-stride-2":
        # Q-nope's inner stride is a runtime argument here and holds 2: half the columns.
        desc = _desc(inner="arg")
        wide = torch.randn(Z, H, N, 2 * DN, device=D, dtype=torch.float16)
        kargs = _kargs(over={0: wide, 6: wide.stride(0), 7: wide.stride(1), 8: wide.stride(2), 9: 2})
    elif case == "stride-over-32-bits":
        # one batch, so the batch stride multiplies nothing and any value is in bounds
        kargs = _kargs(over={10: 1 << 32})
    elif case == "tensor-subclass":
        kargs[1] = kargs[1].as_subclass(_Tensor)
    elif case == "function-mode":
        from torch.overrides import TorchFunctionMode

        class mode(TorchFunctionMode):
            seen = []

            def __torch_function__(self, func, types, args=(), kwargs=None):
                type(self).seen.append(getattr(func, "__name__", ""))
                return func(*args, **(kwargs or {}))

    elif case == "dispatch-mode":
        from torch.utils._python_dispatch import TorchDispatchMode

        class mode(TorchDispatchMode):
            seen = []

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                type(self).seen.append(str(func))
                return func(*args, **(kwargs or {}))

    elif case == "replaced-cat":
        real, seen = torch.cat, []
        monkeypatch.setattr(torch, "cat", lambda *a, **k: (seen.append(1), real(*a, **k))[1])
    elif case == "replaced-contiguous":
        real_c, seen = torch.Tensor.contiguous, []
        monkeypatch.setattr(
            torch.Tensor, "contiguous", lambda self, *a, **k: (seen.append(1), real_c(self, *a, **k))[1]
        )
    if case == "stride-over-32-bits":
        # Whatever the concatenating path makes of such a stride, the direct kernel, whose
        # address arithmetic is 32-bit, is never asked for and the outcome is the same.
        monkeypatch.setattr(fa_dispatch, "_MLA_DIRECT_INPUTS", False)
        reference, expected = _FakeRT(), None
        expected = _dispatch_mla(reference, desc, kargs, grid=(2, Z * H, 1))
        monkeypatch.setattr(fa_dispatch, "_MLA_DIRECT_INPUTS", True)
        assert _dispatch_mla(rt, desc, kargs, grid=(2, Z * H, 1)) is expected
        assert DIRECT_MSL not in rt.asked and rt.asked == reference.asked
        assert len(rt.calls) == len(reference.calls)
        return
    if mode is not None:
        with mode():
            assert _dispatch_mla(rt, desc, kargs, grid=(2, Z * H, 1)) is True
        assert any("cat" in name for name in mode.seen), "the mode no longer sees the concatenation"
    else:
        assert _dispatch_mla(rt, desc, kargs, grid=(2, Z * H, 1)) is True
    assert len(rt.calls) == 1 and _concatenated(rt)
    if case in ("replaced-cat", "replaced-contiguous"):
        assert len(seen) == 2
    if case == "library-fails":
        assert rt.asked == [DIRECT_MSL, BASE_MSL] and DIRECT_MSL in rt.unsupported and BASE_MSL not in rt.unsupported
        assert _dispatch_mla(rt, desc, kargs, grid=(2, Z * H, 1)) is True
        assert rt.asked == [DIRECT_MSL, BASE_MSL, BASE_MSL], "asked again for a text that does not build"


@requires_gpu
def test_a_refused_launch_is_refused_before_either_kernel_is_asked_for():
    rt = _FakeRT()
    assert _dispatch_mla(rt, _desc(), _kargs(over={8: 10 * DN}), grid=(2, Z * H, 1)) is False
    assert not rt.calls and not rt.asked


# ------------------------------------------------------------------ the public launcher
def _kernel():
    p = pathlib.Path(__file__).with_name("test_fa_asymmetric.py")
    spec = importlib.util.spec_from_file_location("mla_direct_src", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = mod._mla_prescaled_fwd
    if hasattr(fn, "device_caches"):
        fn.device_caches.clear()
    return fn


@pytest.fixture
def cold_gpu_caches(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_MSL_CACHE_DIR", str(tmp_path / "msl"))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))


@pytest.fixture
def chosen(monkeypatch):
    """What each launch chose: the direct text, or None for the concatenating kernel."""
    picks, descriptors = [], []
    real = fa_dispatch._mla_direct_inputs

    def spy(rt, torch_module, descriptor, dims, extents, views):
        text = real(rt, torch_module, descriptor, dims, extents, views)
        picks.append(text)
        descriptors.append(descriptor)
        return text

    monkeypatch.setattr(fa_dispatch, "_mla_direct_inputs", spy)
    return picks, descriptors


def _st(t):
    return tuple(t.stride(i) for i in range(4))


def _launch(fn, tensors, strides=None):
    flat = [s for st in (strides or [_st(x) for x in tensors]) for s in st]
    try:
        fn[(N // 32, Z * H)](*tensors, *flat, Z, H, N, 32, 32, DN, DR, DV, False)
        torch.mps.synchronize()
    except MetalNonRecoverableError:
        return "refused"
    return "computed"


def _ref(qn, qr, kn, kr, v):
    q, k = torch.cat([qn, qr], dim=-1), torch.cat([kn, kr], dim=-1)
    return F.scaled_dot_product_attention(q.float(), k.float(), v.float(), scale=1.0 / math.sqrt(DN + DR))


def _padded(seed, pad=1):
    torch.manual_seed(seed)
    mk = lambda d, i: torch.randn(Z, H, N, d + pad * (i + 1), device=D, dtype=torch.float16)
    qn, qr, kn, kr, v = (mk(d, i) for i, d in enumerate((DN, DR, DN, DR, DV)))
    out = torch.full((Z, H, N, DV + 1), float("nan"), device=D, dtype=torch.float16)
    return [qn, qr, kn, kr, v, out]


def _both(fn, monkeypatch, tensors, strides=None):
    """Launch once on each path into a poisoned output; return the two states and byte images."""
    states, images = [], []
    for direct in (True, False):
        monkeypatch.setattr(fa_dispatch, "_MLA_DIRECT_INPUTS", direct)
        tensors[5].fill_(float("nan"))
        states.append(_launch(fn, tensors, strides))
        images.append(tensors[5].cpu().numpy().copy())
    return states, images


@requires_gpu
def test_the_public_launch_takes_the_direct_kernel_and_matches_the_concatenation(cold_gpu_caches, chosen, monkeypatch):
    picks, descriptors = chosen
    fn = _kernel()
    tensors = _padded(211)
    states, images = _both(fn, monkeypatch, tensors)
    assert states == ["computed", "computed"]
    assert type(picks[0]) is str and "QR[" in picks[0] and picks[1] is None
    assert descriptors[0][17][0] == "mla_direct_inputs_v1" and descriptors[0][17][1] == picks[0]
    assert np.array_equal(images[0].view(np.uint16), images[1].view(np.uint16))
    qn, qr, kn, kr, v, out = tensors
    exp = _ref(qn[..., :DN], qr[..., :DR], kn[..., :DN], kr[..., :DR], v[..., :DV])
    assert (out[..., :DV].float() - exp).abs().max().item() < 5e-2
    assert bool(out[..., DV].isnan().all())


@requires_gpu
def test_a_later_write_to_an_input_is_seen_by_the_next_launch(cold_gpu_caches, chosen, monkeypatch):
    picks, _ = chosen
    fn = _kernel()
    tensors = _padded(212)
    monkeypatch.setattr(fa_dispatch, "_MLA_DIRECT_INPUTS", True)
    assert _launch(fn, tensors) == "computed"
    first = tensors[5].cpu().numpy().copy()
    torch.manual_seed(213)
    for i in (1, 3):  # Q-rope and K-rope, in place
        tensors[i].copy_(torch.randn_like(tensors[i]))
    states, images = _both(fn, monkeypatch, tensors)
    assert states == ["computed", "computed"] and type(picks[0]) is str and type(picks[1]) is str
    assert np.array_equal(images[0].view(np.uint16), images[1].view(np.uint16))
    assert not np.array_equal(images[0].view(np.uint16), first.view(np.uint16))


@requires_gpu
@pytest.mark.parametrize("role", [0, 1, 2, 3])
def test_views_with_offsets_and_exceptional_values_match(cold_gpu_caches, chosen, monkeypatch, role):
    picks, _ = chosen
    fn = _kernel()
    tensors = _padded(220 + role, pad=2)
    d = (DN, DR, DN, DR)[role]
    torch.manual_seed(230 + role)
    storage = torch.randn(7 + Z * H * N * (d + 5), device=D, dtype=torch.float16)
    view = storage[7:].view(Z, H, N, d + 5)
    view[0, 1, 3, 2] = float("inf")
    view[0, 0, N - 1, d - 1] = float("nan")
    view[..., d:] = 64.0  # the padding dominates if it is ever read
    tensors[role] = view
    states, images = _both(fn, monkeypatch, tensors)
    assert states == ["computed", "computed"] and type(picks[0]) is str and picks[1] is None
    assert np.array_equal(images[0].view(np.uint16), images[1].view(np.uint16))


@requires_gpu
@pytest.mark.parametrize("role", [1, 3])
def test_an_output_over_a_rope_input_is_refused_on_both_paths(cold_gpu_caches, chosen, monkeypatch, role):
    fn = _kernel()
    torch.manual_seed(240)
    mk = lambda d: torch.randn(Z, H, N, d, device=D, dtype=torch.float16)
    tensors = [mk(DN), mk(DR), mk(DN), mk(DR), mk(DV), None]
    storage = torch.randn(Z, H, N, DV, device=D, dtype=torch.float16)
    tensors[role] = storage[..., :DR]
    tensors[5] = storage
    before = storage.cpu().numpy().copy()
    states = []
    for direct in (True, False):
        monkeypatch.setattr(fa_dispatch, "_MLA_DIRECT_INPUTS", direct)
        states.append(_launch(fn, tensors))
    assert states == ["refused", "refused"]
    assert np.array_equal(storage.cpu().numpy().view(np.uint16), before.view(np.uint16))


@requires_gpu
def test_a_runtime_inner_stride_publishes_no_direct_kernel(cold_gpu_caches, chosen, monkeypatch):
    """An inner stride that is not the folded constant 1 is a different kernel: it has no
    direct text, and the launch concatenates."""
    picks, descriptors = chosen
    fn = _kernel()
    tensors = _padded(250)
    torch.manual_seed(251)
    wide = torch.randn(Z, H, N, 2 * DR, device=D, dtype=torch.float16)
    tensors[1] = wide
    strides = [_st(x) for x in tensors]
    strides[1] = (wide.stride(0), wide.stride(1), wide.stride(2), 2)
    monkeypatch.setattr(fa_dispatch, "_MLA_DIRECT_INPUTS", True)
    tensors[5].fill_(float("nan"))
    state = _launch(fn, tensors, strides)
    if state == "refused":
        assert not picks or picks[-1] is None
        return
    assert picks == [None] and descriptors[0][17] is None
    qn, qr, kn, kr, v, out = tensors
    exp = _ref(qn[..., :DN], wide[..., ::2], kn[..., :DN], kr[..., :DR], v[..., :DV])
    assert (out[..., :DV].float() - exp).abs().max().item() < 5e-2


@requires_gpu
def test_a_direct_text_that_does_not_build_falls_back_before_anything_is_submitted(
    cold_gpu_caches, chosen, monkeypatch
):
    from triton_msl.backend.compile_shader_runtime import CompileShaderRuntime

    picks, _ = chosen
    real, asked = CompileShaderRuntime.get_library, []

    def get_library(self, msl):
        asked.append("direct" if "QR[" in msl else "base")
        if "QR[" in msl:
            raise RuntimeError("the direct text does not build")
        return real(self, msl)

    from triton_msl.backend.driver import _get_compile_shader_runtime

    # The runtime is one per process and remembers a text that did not build: give this
    # test its own memory, so the texts it sets aside are not set aside for later tests.
    monkeypatch.setattr(_get_compile_shader_runtime(), "_unsupported", set())
    monkeypatch.setattr(CompileShaderRuntime, "get_library", get_library)
    monkeypatch.setattr(fa_dispatch, "_MLA_DIRECT_INPUTS", True)
    fn = _kernel()
    tensors = _padded(260)
    assert _launch(fn, tensors) == "computed"
    assert _launch(fn, tensors) == "computed"
    assert asked == ["direct", "base", "base"] and type(picks[0]) is str and picks[1] is None
    qn, qr, kn, kr, v, out = tensors
    exp = _ref(qn[..., :DN], qr[..., :DR], kn[..., :DN], kr[..., :DR], v[..., :DV])
    assert (out[..., :DV].float() - exp).abs().max().item() < 5e-2


@requires_gpu
def test_a_kernel_restored_from_the_disk_cache_still_takes_the_direct_kernel(cold_gpu_caches, chosen, monkeypatch):
    picks, descriptors = chosen
    monkeypatch.setattr(fa_dispatch, "_MLA_DIRECT_INPUTS", True)
    tensors = _padded(270)
    assert _launch(_kernel(), tensors) == "computed"
    first = tensors[5].cpu().numpy().copy()
    tensors[5].fill_(float("nan"))
    assert _launch(_kernel(), tensors) == "computed"  # a new function object, the same cache directories
    assert type(picks[0]) is str and picks[1] == picks[0]
    assert tuple(descriptors[1][17]) == tuple(descriptors[0][17])
    assert np.array_equal(first.view(np.uint16), tensors[5].cpu().numpy().view(np.uint16))


@requires_gpu
def test_a_direct_launch_that_fails_after_submission_is_not_retried_by_concatenating():
    class Failing(_FakeRT):
        def dispatch(self, lib, name, kargs, *, threads, group_size):
            super().dispatch(lib, name, kargs, threads=threads, group_size=group_size)
            raise RuntimeError("the device rejected the launch")

    from triton_msl.errors import PostSubmitError

    rt = Failing()
    with pytest.raises(PostSubmitError):
        _dispatch_mla(rt, _desc(), _kargs(), grid=(2, Z * H, 1))
    assert len(rt.calls) == 1 and rt.calls[0][0] == ("lib", DIRECT_MSL) and rt.asked == [DIRECT_MSL]
    assert not rt.unsupported
