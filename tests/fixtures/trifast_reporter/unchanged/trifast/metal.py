"""Ahead-of-time compilation of the trifast kernels to Metal ``.metallib`` files.

On Apple silicon there is no Triton runtime to JIT through and no CUDA to autotune against, so the
four kernels are compiled ahead of time and dispatched by whatever host owns the buffers — for us,
jax-mps' ``mps.metal_kernel_lib`` custom call, driven from Julia via Reactant.

Two things are handled here rather than in the kernels:

* **The kernels take no stride arguments.** Metal exposes only 31 buffer slots and trifast passes
  around twenty strides, which overflows the argument table outright. Every tensor is contiguous,
  so the kernels derive their strides from ``N`` and ``DIM`` instead. That also makes the compiled
  code independent of the sequence length: ``dim`` is the entire cache key, and one build covers
  every ``N`` and every head count.
* **``PADDED=True``.** Buffers are padded up to whole tiles and the boundary masks are dropped.

Callers must pass
``N`` = the PADDED extent at dispatch, and express real masking through the pair-mask tensor
rather than through the logical sequence length — see ``describe()``.

    from trifast.metal import build
    desc = build(dim=32)

Block sizes are build parameters rather than module constants, because they are the only
real tuning knob: the threadgroup size is *derived* from them (see ``THREADGROUP_NOTE``)
and cannot be set independently.
"""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path

import platformdirs

#: Defaults for the two block sizes. Both are `build()` parameters — see the note on
#: tuning them at `MAX_TILE_ELEMENTS`.
DEFAULT_BLOCK_J = 32
DEFAULT_BLOCK_K = 32

#: Metal caps a threadgroup at 1024 threads. triton-msl assigns one tile element per
#: thread, so a kernel whose largest tile exceeds this is lowered through a
#: multi-element-per-thread wrapping loop instead. That path currently mis-compiles two
#: constructs these kernels rely on (a loop-carried 2-D accumulator, and loop-carried
#: pointer tensors — the latter SILENTLY), so `build()` refuses to cross it by default.
#: Pass `allow_large_tiles=True` to override once the backend handles it.
MAX_TILE_ELEMENTS = 1024

THREADGROUP_NOTE = """\
The threadgroup size is NOT a free parameter. triton-msl derives it from the kernel's tile
shape (the product of the `tl.arange` extents) and reports it as `metadata.block_size`;
`metadata.num_warps` is unrelated and is a fixed 4 regardless of tile size, so sizing a
dispatch from `num_warps * 32` under-dispatches and leaves most of the tile unwritten
(silently). Each kernel's descriptor entry carries its own `threadgroup` value read from
`block_size` — dispatch with that, per kernel, and never with a hardcoded constant."""

#: Which pointer arguments each kernel writes. Everything else it reads.
OUTPUTS = {
    "_fwd": ("o_ptr", "lse_ptr"),
    "_bwd_q": ("d_ptr", "dq_ptr"),      # also produces `delta` for the other two
    "_bwd_kv": ("dk_ptr", "dv_ptr"),
    "_bwd_b": ("db_ptr",),
}

#: Grid each kernel must be dispatched with, in threadgroups, as a function of the padded extent
#: `n` and the batch*head count `bh`. Not baked into the library — `n` and `bh` are only known at
#: dispatch. Templated on the block sizes: `_fwd`/`_bwd_q` tile the j axis, `_bwd_kv` tiles k, and
#: `_bwd_b` tiles both (its program ids are `pid_j, pid_k, pid_h`).
_GRID_TEMPLATES = {
    "_fwd": "(n // {block_j}, n, bh)",
    "_bwd_q": "(n // {block_j}, n, bh)",
    "_bwd_kv": "(n // {block_k}, n, bh)",
    "_bwd_b": "(n // {block_j}, n // {block_k}, bh)",
}


def cache_dir() -> Path:
    d = Path(os.environ.get("TRIFAST_METAL_CACHE")
             or platformdirs.user_cache_dir("trifast", "metal"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _unwrap(fn):
    """Peel the @autotune wrapper off to reach the underlying JITFunction.

    Autotuning is a CUDA-only concern here — the configs are tuned against a device we do not have,
    and the Metal blocks are fixed at 32 — so compilation targets the bare kernel.
    """
    while not hasattr(fn, "__name__") and hasattr(fn, "fn"):
        fn = fn.fn
    return fn


def _strides(params, n: int, dim: int):
    """Contiguous strides, grouped by the tensor each `stride_<tensor><axis>` name belongs to.

    A four-stride group is a ``[bh, n, n, dim]`` tensor; a three-stride group is ``[bh, n, n]``.
    """
    groups: dict[str, list[str]] = {}
    for nm in params:
        if nm.startswith("stride_"):
            groups.setdefault(nm[len("stride_"):][:-1], []).append(nm)
    wide, flat = (n * n * dim, n * dim, dim, 1), (n * n, n, 1)
    out = {}
    for members in groups.values():
        for nm, v in zip(members, wide if len(members) == 4 else flat):
            out[nm] = v
    return out


def _signature(fn, dim: int, block_j: int, block_k: int):
    # Strides are no longer arguments: the kernels derive them from N and DIM, which is what
    # makes one library serve every sequence length.
    # Use Triton's own parameter list rather than inspect: the signature dict has to line up
    # exactly with `JITFunction.params`, and `inspect.signature` on a JITFunction does not
    # necessarily reproduce that ordering (it fails deep inside ast_to_ttir if it does not).
    params = {p.name: p for p in fn.params}
    sig, ce, order = {}, {}, []
    for name, p in params.items():
        if p.is_constexpr:
            sig[name] = "constexpr"
        elif name.endswith("_ptr"):
            sig[name] = "*i1" if name.startswith(("mask", "m_")) else "*fp32"
            order.append((name, "ptr", "bool" if sig[name] == "*i1" else "f32"))
        elif name in ("sm_scale", "neg_inf"):
            sig[name] = "fp32"
            order.append((name, "scalar", "f32"))
        else:
            sig[name] = "i32"
            order.append((name, "scalar", "i32"))
    for key, val in (("DIM", dim), ("BLOCK_J", block_j), ("BLOCK_K", block_k),
                     # Only an autotune key upstream; never referenced in a kernel body, so its value
                     # cannot affect codegen. Pinned so it does not smuggle N back into the library.
                     ("CLOSEST_N", 1024), ("PADDED", True)):
        if key in sig:
            ce[key] = val
    return sig, ce, order


def build(dim: int = 32, *, block_j: int = DEFAULT_BLOCK_J, block_k: int = DEFAULT_BLOCK_K,
          force: bool = False, allow_large_tiles: bool = False) -> dict:
    """Compile all four kernels for a head dim and return a dispatch descriptor.

    The result covers **every** sequence length and head count: the kernels derive their strides
    from `N` at runtime, and the head count only selects the dispatch grid. `dim` and the two block
    sizes are what is baked in, so together they are the whole cache key.

    `block_j` / `block_k` are the tuning knobs. The threadgroup size is *not* — it follows from
    them; see `THREADGROUP_NOTE`. Because tuning is occupancy-driven and these grids are already
    large (`n // block * n * bh` threadgroups), expect modest gains; measure on the target Mac
    rather than branching on chip generation.

    The descriptor is JSON-serialisable and records, per kernel, the library path, the ordered
    argument list (so a host can build its buffer table), which pointers are outputs, the grid
    formula to dispatch with, and the threadgroup size to dispatch it at.
    """
    # The largest tile any of the four kernels materialises. `_fwd`/`_bwd_q` accumulate
    # [BLOCK_J, DIM], `_bwd_kv` accumulates [BLOCK_K, DIM], `_bwd_b` accumulates [BLOCK_J, BLOCK_K].
    largest_tile = max(block_j * dim, block_k * dim, block_j * block_k)
    if largest_tile > MAX_TILE_ELEMENTS and not allow_large_tiles:
        raise ValueError(
            f"largest tile is {largest_tile} elements (dim={dim}, block_j={block_j}, "
            f"block_k={block_k}), over Metal's {MAX_TILE_ELEMENTS}-thread threadgroup cap. "
            "triton-msl would lower these through its multi-element-per-thread path, which "
            "currently mis-compiles a loop-carried 2-D accumulator (loudly) and loop-carried "
            "pointer tensors (SILENTLY). Reduce block_j/block_k/dim, or pass "
            "allow_large_tiles=True to override."
        )

    # The compiled code depends only on DIM and the block sizes: N is a runtime argument and
    # `heads` only selects the dispatch grid, so neither belongs in the key.
    out = cache_dir() / f"trifast_d{dim}_j{block_j}_k{block_k}"
    manifest = out.with_suffix(".json")
    if manifest.exists() and not force:
        return json.loads(manifest.read_text())

    # Imported lazily: this pulls in the Metal backend, which is only present on macOS.
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile
    from triton_msl.backend.compiler import MetalBackend

    # The libdevice module map lives behind torch._inductor. These kernels use no extern math, and
    # requiring torch just to compile would be gratuitous on a machine with no GPU training stack.
    MetalBackend.get_module_map = lambda self: {}

    from trifast.triton import _bwd_b, _bwd_kv, _bwd_q, _fwd

    out.mkdir(parents=True, exist_ok=True)
    desc = {"dim": dim, "block_j": block_j, "block_k": block_k,
            "dispatch": "threadgroups", "kernels": {}}

    for fn in (_fwd, _bwd_q, _bwd_kv, _bwd_b):
        jit_fn = _unwrap(fn)
        name = jit_fn.__name__
        sig, ce, order = _signature(jit_fn, dim, block_j, block_k)
        compiled = triton_compile(ASTSource(fn=jit_fn, signature=sig, constexprs=ce),
                                  target=GPUTarget("mps", 0, 32))
        path = out / f"{name}.metallib"
        path.write_bytes(compiled.asm["metallib"])

        # The thread count the emitted MSL actually indexes over. NOT num_warps * 32 —
        # see THREADGROUP_NOTE. Each kernel gets its own: they do not all have the same
        # largest tile (`_bwd_b`'s is [BLOCK_J, BLOCK_K], the others' involve DIM).
        threadgroup = getattr(compiled.metadata, "block_size", None)
        if not threadgroup:
            raise RuntimeError(
                f"{name}: triton-msl reported no metadata.block_size, so the threadgroup size "
                "cannot be determined. Refusing to guess — an under-sized dispatch leaves most "
                "of the tile unwritten and fails silently."
            )

        desc["kernels"][name] = {
            "threadgroup": [threadgroup, 1, 1],
            "path": str(path),
            "args": [{"name": a, "kind": k, "dtype": d} for a, k, d in order],
            "outputs": list(OUTPUTS[name]),
            "grid": _GRID_TEMPLATES[name].format(block_j=block_j, block_k=block_k),
        }

    manifest.write_text(json.dumps(desc, indent=2))
    return desc


def describe() -> str:
    """The dispatch contract a host must honour. Getting any of these wrong is silent, not loud."""
    return inspect.cleandoc("""
        * Tensors are contiguous and padded to a whole number of tiles in both n axes
          (a multiple of block_j and of block_k — 32 each by default):
            q, k, v, o, do, dq, dk, dv : [bh, n, n, dim]      (bh = batch * heads)
            b, db, lse, delta          : [bh, n, n]
            mask                       : [batch, n, n], bool, True == masked out
        * Pass N = n (the PADDED extent), never the logical sequence length. A non-uniform index
          mask is mis-compiled by triton-msl on the tile that straddles the logical N; keeping the
          index masks uniformly true avoids that path entirely. Express real masking — including
          the padded region — through the `mask` tensor, which lowers correctly.
        * Zero the padded region of q/k/v/b. Padded rows then produce finite garbage (neg_inf is
          finite, so nothing becomes NaN); slice the logical region back out.
        * `_bwd_q` must run first: it also writes `delta`, which `_bwd_kv` and `_bwd_b` consume.
        * `_bwd_b` takes its scalars as (sm_scale, neg_inf, H, N) — H and N are swapped relative to
          the other three kernels. The `args` list in the descriptor already has the right order.
        * Dispatch by threadgroups, using each kernel's OWN `threadgroup` value from its
          descriptor entry — they are not all the same, and it is not `num_warps * 32`.
          See THREADGROUP_NOTE.
    """)
