"""End-to-end numerical gate for a matching optional native compiler build."""

import hashlib
import itertools
import os

import pytest
import torch
import triton
import triton.language as tl


@triton.jit
def _dense_dot(a, b, c, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    rows = tl.arange(0, M)
    cols = tl.arange(0, N)
    depth = tl.arange(0, K)
    lhs = tl.load(a + rows[:, None] * K + depth[None, :])
    rhs = tl.load(b + depth[:, None] * N + cols[None, :])
    tl.store(c + rows[:, None] * N + cols[None, :], tl.dot(lhs, rhs, input_precision="ieee"))


def _bits(tensor):
    return tensor.detach().cpu().contiguous().numpy().tobytes()


def run_comparison_cell(route, shape, device, monkeypatch):
    from triton_msl.backend.driver import MetalUtils

    m, n, k = shape
    generator = torch.Generator().manual_seed(331 + m * 11 + n * 5 + k)
    loads = {}
    dispatches = []
    from triton_msl.backend.driver import _validate_packed_pipeline

    original_load = MetalUtils.load_binary
    original_launch = MetalUtils.launch

    def load(self, name, kernel, *args, **kwargs):
        result = original_load(self, name, kernel, *args, **kwargs)
        loads[id(result[1])] = (result[1], hashlib.sha256(kernel).hexdigest())
        return result

    def launch(self, pipeline_state, grid, threadgroup_size, *args, **kwargs):
        dispatches.append((pipeline_state, tuple(grid), tuple(threadgroup_size)))
        return original_launch(self, pipeline_state, grid, threadgroup_size, *args, **kwargs)

    monkeypatch.setattr(MetalUtils, "load_binary", load)
    monkeypatch.setattr(MetalUtils, "launch", launch)
    results = []
    for exact in (True, False):
        if exact:
            a0 = torch.randint(-5, 6, (m, k), generator=generator).float()
            b0 = torch.randint(-5, 6, (k, n), generator=generator).float()
        else:
            a0 = torch.randn(m, k, generator=generator)
            b0 = torch.randn(k, n, generator=generator)
        expected = a0.double() @ b0.double()
        bound = 4 * k * 2.0**-24 * (a0.abs().double() @ b0.abs().double())
        a, b = a0.to(device), b0.to(device)
        last = None
        for poison in (-777.0, 953.0):
            buf = torch.full((m * n + 32,), poison, device=device)
            c = buf[16:-16].view(m, n)
            before = len(dispatches)
            compiled = _dense_dot[(1,)](a, b, c, M=m, N=n, K=k)
            assert compiled.metadata.binary_route == route, compiled.metadata.cpp_fallback_reason
            assert len(dispatches) == before + 1
            ps, grid, threads = dispatches[-1]
            assert ps is compiled.function
            sha = hashlib.sha256(compiled.asm["metallib"]).hexdigest()
            # The loader registry also covers a specialization loaded in an earlier cell.
            _validate_packed_pipeline(ps, compiled.metadata.name, sha)
            if id(ps) in loads:
                assert loads[id(ps)] == (ps, sha)
            assert grid == (1, 1, 1)
            if route == "cpp":
                assert threads == (m * n, 1, 1)
                assert sha == compiled.metadata.cpp_scalar_cfg_metallib_sha256
            observed = c.cpu()
            delta = (observed.double() - expected).abs()
            assert torch.isfinite(observed).all()
            assert torch.equal(observed.double(), expected) if exact else (delta <= bound).all()
            assert torch.all(buf[:16].cpu() == poison) and torch.all(buf[-16:].cpu() == poison)
            assert torch.equal(a.cpu(), a0) and torch.equal(b.cpu(), b0)
            payload = _bits(observed)
            if last is not None:
                assert payload == last
            last = payload
        results.append(
            {
                "exact": exact,
                "sha256": hashlib.sha256(last).hexdigest(),
                "binary": sha,
                "max_abs": delta.max().item(),
                "output": last.hex(),
                "loaded_in_cell": id(ps) in loads,
            }
        )
    return results


@pytest.mark.parametrize("shape", list(itertools.product((16, 32), repeat=3)))
@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_optional_cpp_dense_dot(monkeypatch, shape, device):
    if os.environ.get("TRITON_MSL_USE_CPP") != "1":
        pytest.skip("requires the optional C++ compiler")
    pytest.importorskip("triton_msl._triton_msl_cpp")
    run_comparison_cell("cpp", shape, device, monkeypatch)
