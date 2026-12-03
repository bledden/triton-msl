# The two files under tests/fixtures/trifast_reporter/unchanged/ are byte copies from the
# reporter's TriFast fork (MIT License, third_party/trifast/LICENSE); see PROVENANCE.txt there.
"""The reporter's own ``build(dim=32)`` on the reporter's own kernel file, both unchanged.

``trifast.metal.build`` compiles ``_fwd``, ``_bwd_q``, ``_bwd_kv`` and ``_bwd_b`` ahead of time
with ``PADDED=True``: tensors padded to whole tiles, ``N`` the padded extent, no boundary mask
on any output store. A host other than this package then dispatches the libraries, so nothing
here can refuse a launch: each compiled kernel has to be the source program for every ``N``.

The build has to complete, and the four kernels, launched in the reporter's order on padded
tensors, have to give the gradients a float64 autograd of the same attention gives, in every
cell of the padded tensors.
"""

import hashlib
import importlib
import math
import sys
import types
from pathlib import Path

import pytest
import torch
import triton  # before triton_msl.backend: triton discovers its backends on import

FIXTURE = Path(__file__).parent / "fixtures/trifast_reporter/unchanged"
SHA256 = {
    "trifast/triton.py": "11313cc660cc10c9da151692726798aa0240fe9915e694ea835e4a6247f0365d",
    "trifast/metal.py": "6e5212cf0b1ea415b2ff3129b019eeeb40e5b5c6aa338688e30b32732e871574",
}
KERNELS = ("_fwd", "_bwd_q", "_bwd_kv", "_bwd_b")
BLOCK, DIM = 32, 32

requires_mps = pytest.mark.skipif(
    not (torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")),
    reason="needs MPS + compile_shader",
)


def test_the_fixture_is_the_reporters_files():
    for name, digest in SHA256.items():
        assert hashlib.sha256((FIXTURE / name).read_bytes()).hexdigest() == digest, name


@pytest.fixture
def reporter(monkeypatch, tmp_path):
    """The reporter's ``trifast.metal`` and ``trifast.triton``, imported from the unchanged files.

    Outside those files stand three modules the package would bring along: its CUDA autotuner
    (the Metal build unwraps it), the autotuner's configurations and ``platformdirs``, which
    only names a cache directory this fixture supplies.
    """
    from triton_msl.backend.compiler import MetalBackend

    for key in ("TRITON_MSL_CACHE_DIR", "TRITON_CACHE_DIR", "TRIFAST_METAL_CACHE"):
        (tmp_path / key).mkdir()
        monkeypatch.setenv(key, str(tmp_path / key))
    # build() replaces this method on the class; put it back afterwards.
    monkeypatch.setattr(MetalBackend, "get_module_map", MetalBackend.get_module_map)
    package = types.ModuleType("trifast")
    package.__path__ = [str(FIXTURE / "trifast")]
    tune = types.ModuleType("trifast.autotune")
    tune.autotune = lambda **kwargs: lambda fn: fn
    helpers = types.ModuleType("trifast.autotune_helpers")
    for name in KERNELS:
        setattr(helpers, name + "_configs", [])
    dirs = types.ModuleType("platformdirs")
    for name, module in {
        "trifast": package,
        "trifast.autotune": tune,
        "trifast.autotune_helpers": helpers,
        "platformdirs": sys.modules.get("platformdirs", dirs),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    for name in ("trifast.metal", "trifast.triton"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    metal = importlib.import_module("trifast.metal")
    kernels = importlib.import_module("trifast.triton")
    yield metal, kernels
    for name in ("trifast.metal", "trifast.triton"):
        sys.modules.pop(name, None)


@requires_mps  # the build asks Metal for a device to make each library
def test_the_reporters_build_completes(reporter):
    metal, _ = reporter
    description = metal.build(dim=DIM)
    assert tuple(description["kernels"]) == KERNELS
    for name, entry in description["kernels"].items():
        assert Path(entry["path"]).stat().st_size > 0, name
        assert entry["threadgroup"][0] > 0 and entry["threadgroup"][1:] == [1, 1], name


def _lowered(reporter, name):
    from tests.test_fa_bwd_routing import _build_lowerer

    metal, kernels = reporter
    fn = metal._unwrap(getattr(kernels, name))
    signature, constants, _ = metal._signature(fn, DIM, BLOCK, BLOCK)
    assert constants["PADDED"] is True
    lowerer = _build_lowerer(fn, {n: t for n, t in signature.items() if t != "constexpr"}, constants)
    return lowerer, lowerer.lower()


@pytest.mark.parametrize("name,maker", [("_bwd_q", "dQ + delta"), ("_bwd_kv", "dK/dV"), ("_bwd_b", "dbias")])
def test_each_backward_kernel_is_lowered_by_its_backward_maker(reporter, name, maker):
    lowerer, source = _lowered(reporter, name)
    assert f"kernel void {name}(" in source
    assert f"backward {maker} " in source
    assert lowerer._flash_attention[0] == "flash_attention"


def _problem(n_logical, n, heads, batch, seed):
    """Padded tensors as the reporter describes them: zero past the logical extent, the pair
    mask true there, and at least one key left to every row inside it."""
    gen = torch.Generator().manual_seed(seed)
    bh = batch * heads
    t = {}
    for name in ("q", "k", "v", "do"):
        t[name] = torch.zeros(bh, n, n, DIM)
        t[name][:, :n_logical, :n_logical] = torch.randn(bh, n_logical, n_logical, DIM, generator=gen) * 0.7
    t["b"] = torch.zeros(bh, n, n)
    t["b"][:, :n_logical, :n_logical] = torch.randn(bh, n_logical, n_logical, generator=gen) * 0.7
    mask = torch.ones(batch, n, n, dtype=torch.bool)
    inner = torch.rand(batch, n_logical, n_logical, generator=gen) < 0.2
    inner[:, :, 0] = False
    mask[:, :n_logical, :n_logical] = inner
    t["mask"] = mask
    return t


def _autograd(t, heads, scale, sentinel):
    """Float64 autograd of the attention the four kernels implement."""
    q, k, v, b = (t[name].double().requires_grad_(True) for name in ("q", "k", "v", "b"))
    scores = torch.einsum("hijd,hikd->hijk", q, k * scale) + b[:, None]
    masked = t["mask"].repeat_interleave(heads, 0)[:, :, None, :]
    scores = torch.where(masked, torch.tensor(float(sentinel), dtype=torch.float64), scores)
    lse = torch.logsumexp(scores, -1)
    o = torch.einsum("hijk,hikd->hijd", torch.exp(scores - lse[..., None]), v)
    do = t["do"].double()
    (o * do).sum().backward()
    return {
        "o": o.detach(),
        "lse": lse.detach(),
        "delta": (o.detach() * do).sum(-1),
        "dq": q.grad,
        "dk": k.grad,
        "dv": v.grad,
        "db": b.grad,
    }


POISON = 77.0
GUARD = 256  # bytes on either side of every buffer that no kernel may write


def _dispatch(entry, name, n, bh, values):
    """Run one built library as a host that owns the buffers would: the descriptor's argument
    order, grid formula and threadgroup size, nothing from this package's launcher."""
    import Foundation
    import Metal

    device = Metal.MTLCreateSystemDefaultDevice()
    library, error = device.newLibraryWithURL_error_(Foundation.NSURL.fileURLWithPath_(entry["path"]), None)
    assert error is None and library is not None, str(error)
    function = library.newFunctionWithName_(name)
    assert function is not None, list(library.functionNames())
    pipeline, error = device.newComputePipelineStateWithFunction_error_(function, None)
    assert error is None and pipeline is not None, str(error)
    threads = entry["threadgroup"][0]
    assert int(pipeline.maxTotalThreadsPerThreadgroup()) >= threads
    grid = eval(entry["grid"], {"__builtins__": {}}, {"n": n, "bh": bh})  # the descriptor's own formula
    bodies = []
    for arg in entry["args"]:
        value = values[arg["name"]]
        if arg["kind"] == "scalar":
            body = (
                torch.tensor([value], dtype=torch.float32 if arg["dtype"] == "f32" else torch.int32).numpy().tobytes()
            )
        else:
            assert value.dtype == (torch.bool if arg["dtype"] == "bool" else torch.float32), arg
            body = value.contiguous().numpy().tobytes()
        bodies.append(body)
    buffers = []
    for body in bodies:
        payload = b"\xa5" * GUARD + body + b"\x5a" * GUARD
        buffers.append(
            device.newBufferWithBytes_length_options_(payload, len(payload), Metal.MTLResourceStorageModeShared)
        )
    command = device.newCommandQueue().commandBuffer()
    encoder = command.computeCommandEncoder()
    encoder.setComputePipelineState_(pipeline)
    for index, buffer in enumerate(buffers):
        encoder.setBuffer_offset_atIndex_(buffer, GUARD, index)
    encoder.dispatchThreadgroups_threadsPerThreadgroup_(Metal.MTLSizeMake(*grid), Metal.MTLSizeMake(threads, 1, 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    assert command.status() == Metal.MTLCommandBufferStatusCompleted, str(command.error())
    out = {}
    for arg, body, buffer in zip(entry["args"], bodies, buffers):
        raw = bytes(buffer.contents().as_buffer(len(body) + 2 * GUARD))
        assert raw[:GUARD] == b"\xa5" * GUARD and raw[-GUARD:] == b"\x5a" * GUARD, f"{name} wrote outside {arg['name']}"
        if arg["name"] in entry["outputs"]:
            out[arg["name"]] = torch.frombuffer(bytearray(raw[GUARD:-GUARD]), dtype=torch.float32).reshape(
                values[arg["name"]].shape
            )
        else:
            assert raw[GUARD:-GUARD] == body, f"{name} changed its input {arg['name']}"
    return out


@requires_mps
@pytest.mark.parametrize(
    "n_logical,n,heads,batch",
    [(64, 64, 1, 1), (40, 64, 1, 1), (33, 64, 2, 1), (70, 96, 2, 2), (5, 32, 1, 2)],
)
def test_the_built_libraries_give_the_gradients(reporter, n_logical, n, heads, batch):
    metal, _ = reporter
    built = metal.build(dim=DIM)["kernels"]
    scale, sentinel = 1.0 / math.sqrt(DIM), torch.finfo(torch.float32).min
    t = _problem(n_logical, n, heads, batch, seed=20261202 + n_logical)
    want = _autograd(t, heads, scale, sentinel)
    bh = batch * heads
    wide, flat = (bh, n, n, DIM), (bh, n, n)
    poison = lambda shape: torch.full(shape, POISON)
    v = {
        "q_ptr": t["q"], "k_ptr": t["k"], "v_ptr": t["v"], "b_ptr": t["b"], "do_ptr": t["do"],
        "mask_ptr": t["mask"], "m_ptr": t["mask"],
        "sm_scale": scale, "neg_inf": sentinel, "N": n, "H": heads,
        "o_ptr": poison(wide), "lse_ptr": poison(flat), "d_ptr": poison(flat),
        "dq_ptr": poison(wide), "dk_ptr": poison(wide), "dv_ptr": poison(wide), "db_ptr": poison(flat),
    }  # fmt: skip
    # The forward names its saved log-sum-exp lse_ptr and the backward kernels read it as l_ptr.
    got = _dispatch(built["_fwd"], "_fwd", n, bh, v)
    v.update(o_ptr=got["o_ptr"], lse_ptr=got["lse_ptr"], l_ptr=got["lse_ptr"])
    got.update(_dispatch(built["_bwd_q"], "_bwd_q", n, bh, v))  # first: it writes the delta the others read
    v.update(d_ptr=got["d_ptr"])
    got.update(_dispatch(built["_bwd_kv"], "_bwd_kv", n, bh, v))
    got.update(_dispatch(built["_bwd_b"], "_bwd_b", n, bh, v))
    logical = slice(0, n_logical)
    names = {
        "o_ptr": "o",
        "lse_ptr": "lse",
        "d_ptr": "delta",
        "dq_ptr": "dq",
        "dk_ptr": "dk",
        "dv_ptr": "dv",
        "db_ptr": "db",
    }
    for pointer, name in names.items():
        actual, expected = got[pointer].double(), want[name]
        assert bool(actual.isfinite().all()) and bool((actual != POISON).all()), name
        size = max(1.0, float(expected[:, logical, logical].abs().max()))
        if name in ("o", "lse") and n_logical < n:
            # A padded instance has every key masked, and its V is zero. The forward kernel
            # applies the sentinel to its base-2 scores and converts its maximum to natural
            # units when it saves the log-sum-exp, where log(n) rounds away: O is zero and
            # the saved value is the float32 sentinel times ln 2.
            expected = expected.clone()
            saved = (torch.tensor(sentinel, dtype=torch.float32) * 0.6931471824645996).item()
            expected[:, n_logical:] = 0.0 if name == "o" else saved
        # Every cell of the padded tensors is compared.
        torch.testing.assert_close(actual, expected, atol=2e-4 * size, rtol=2e-4, msg=lambda m: f"{name}: {m}")
