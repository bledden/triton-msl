# triton_msl/autotuning/_fa_dispatch.py
"""FlashAttention zero-copy dispatch (compile_shader, native 2-D grid).

The simdgroup FlashAttention kernel (head_dim=128, BM=32/BN=64) is emitted with a
2-D threadgroup grid ``(n_q_blocks, Z*H, 1)``. That 2-D grid disqualifies it from
the generic 1-D compile_shader fast-path in the driver (which hard-requires
``gridY == gridZ == 1``), so without this it falls through to the host-roundtrip
metallib path -- measured ~2.5-4.2x SLOWER than dispatching the SAME kernel via
compile_shader (the entire gap is dispatch overhead, not the kernel: cs-2d == cs-1d
in cold A/B). On the zero-copy path the kernel beats PyTorch SDPA up to 2.27x
(fp16 full), median 1.29x across the dtype x causal x N matrix.

Unlike the quantized path (fail-CLOSED: the compiled kernel IS the fast dequant
kernel and the host path can't run it), FlashAttention is fail-OPEN: the host
metallib path produces the SAME correct result, just slower. So any miss here
(non-MPS, compile_shader unavailable, opt-out, or a pre-invocation error) returns
False. Once caller-workload invocation is attempted, errors propagate: replay
could apply side effects twice, even when submission/completion is uncertain.

Signature:
    dispatch_flash_attention(rt, descriptor, kernel_name, kargs, gridX, gridY, gridZ,
                             *, launch_exit_hook=None, launch_metadata=None) -> bool

descriptor = ("flash_attention", msl_src, threadgroup_size). kargs is the ordered
non-constexpr arg list (matches the kernel's [[buffer(i)]] order: Q,K,V,Out, 16
strides, Z,H,N). The 2-D dispatch is threads=(gridX*tg, gridY, gridZ),
group_size=(tg, 1, 1) -- exactly the (validated) native-grid launch.
"""

from triton_msl.autotuning._submission import SubmissionState


# The specialization below skips only builtin scalar-resolution operations.
# Foreign converters and replacement builtin bindings keep the original path.
_MLA_TYPE = (0).__class__.__class__
_MLA_INT = (0).__class__
_MLA_BOOL = True.__class__
_MLA_LIST = [].__class__
_MLA_TUPLE = ().__class__
_MLA_STR = "".__class__
_MLA_ISINSTANCE, _MLA_HASATTR, _MLA_LEN = isinstance, hasattr, len
_MLA_RESOLVER_BUILTINS = True
for _mla_fn, _mla_name in ((_MLA_ISINSTANCE, "isinstance"), (_MLA_HASATTR, "hasattr"), (_MLA_LEN, "len")):
    _MLA_RESOLVER_BUILTINS = (
        _MLA_RESOLVER_BUILTINS
        and _MLA_TYPE(_mla_fn) is [].append.__class__
        and _mla_fn.__module__ == "builtins"
        and _mla_fn.__name__ == _mla_name
    )
del _mla_fn, _mla_name


def _mla_builtin_strides(kargs, refs):
    """Resolve three builtin source strides and folded c1, without caching values.

    Every role reads the current argument list anew. Eligibility performs no
    user conversions or attribute reads; a miss leaves those to the original
    resolver, in its original order.
    """
    if not (
        _MLA_RESOLVER_BUILTINS
        and int is _MLA_INT
        and bool is _MLA_BOOL
        and tuple is _MLA_TUPLE
        and isinstance is _MLA_ISINSTANCE
        and hasattr is _MLA_HASATTR
        and len is _MLA_LEN
    ):
        return None
    args_type, refs_type = _MLA_TYPE(kargs), _MLA_TYPE(refs)
    if args_type is not _MLA_LIST and args_type is not _MLA_TUPLE:
        return None
    if refs_type is not _MLA_LIST and refs_type is not _MLA_TUPLE:
        return None
    if len(refs) != 4:
        return None
    a, b, c, d = refs
    if (
        _MLA_TYPE(a) is not _MLA_INT
        or _MLA_TYPE(b) is not _MLA_INT
        or _MLA_TYPE(c) is not _MLA_INT
        or _MLA_TYPE(d) is not _MLA_STR
        or d != "c1"
    ):
        return None
    size = len(kargs)
    if not (0 <= a < size and 0 <= b < size and 0 <= c < size):
        return None
    sa, sb, sc = kargs[a], kargs[b], kargs[c]
    if _MLA_TYPE(sa) is _MLA_INT and _MLA_TYPE(sb) is _MLA_INT and _MLA_TYPE(sc) is _MLA_INT:
        return sa, sb, sc, 1
    return None


# A launch may bind the four source Q/K tensors directly (see ``_mla_direct_inputs``). False
# keeps every launch on the concatenating kernel; tests and paired timings flip it.
_MLA_DIRECT_INPUTS = True
_MLA_UINT_LIMIT = 1 << 32


def _mla_direct_inputs(rt, torch, descriptor, dims, Z_H_N, views):
    """The direct-input kernel text for this launch, or None to concatenate as before.

    The direct kernel reads Q-nope, Q-rope, K-nope and K-rope where they are, so it stands
    in for the concatenating kernel only when nothing but the two copies differs:

    * no builtin this module resolves strides with has been replaced;
    * the sealed descriptor names this kernel, for this key split, and the runtime has not
      marked its text unsupported;
    * each of the four views has the unit inner stride the kernel text assumes, outer
      strides that fit the kernel's 32-bit address arithmetic, and a reach that does too;
    * the four tensors are plain ``torch.Tensor`` objects and neither ``torch.cat``,
      ``Tensor.contiguous`` nor an active torch function or dispatch mode could observe the
      concatenation this launch would otherwise make.

    The launcher has already refused an output that is not apart from every other argument,
    so reading the inputs in place sees the values the concatenation would have copied.
    Anything unexpected here answers None: the concatenating kernel is always correct.
    """
    try:
        # Only identity tests and captured builtins below: a replaced ``len`` or ``int`` in
        # this module would see a call the concatenating path never made.
        if not (
            _MLA_DIRECT_INPUTS is True
            and _MLA_RESOLVER_BUILTINS
            and int is _MLA_INT
            and bool is _MLA_BOOL
            and tuple is _MLA_TUPLE
            and list is _MLA_LIST
            and isinstance is _MLA_ISINSTANCE
            and hasattr is _MLA_HASATTR
            and len is _MLA_LEN
        ):
            return None
        kind = _MLA_TYPE(descriptor)
        if (kind is not _MLA_TUPLE and kind is not _MLA_LIST) or _MLA_LEN(descriptor) != 18:
            return None
        direct = descriptor[17]
        kind = _MLA_TYPE(direct)
        if (kind is not _MLA_TUPLE and kind is not _MLA_LIST) or _MLA_LEN(direct) != 3:
            return None
        tag, text, split = direct
        if (
            _MLA_TYPE(tag) is not _MLA_STR
            or tag != "mla_direct_inputs_v1"
            or _MLA_TYPE(text) is not _MLA_STR
            or not text
            or _MLA_TYPE(split) is not _MLA_INT
            or split != 128
            or dims[0] != 128
            or dims[1] != 64
            or dims[2] != 128
        ):
            return None
        if (
            torch.cat is not torch._C._VariableFunctions.cat
            or torch.Tensor.contiguous is not torch._C.TensorBase.contiguous
            or torch._C._len_torch_function_stack() != 0
            or torch._C._len_torch_dispatch_stack() != 0
        ):
            return None
        for role in ("q", "q_rope", "k", "k_rope"):
            _view, strides, tensor = views[role]
            if _MLA_TYPE(tensor) is not torch.Tensor or tensor.dtype != torch.float16:
                return None
            if _MLA_LEN(strides) != 4 or strides[3] != 1:
                return None
            reach = 1
            for extent, stride in ((Z_H_N[0], strides[0]), (Z_H_N[1], strides[1]), (Z_H_N[2], strides[2])):
                if _MLA_TYPE(stride) is not _MLA_INT or not 0 <= stride < _MLA_UINT_LIMIT:
                    return None
                reach += (extent - 1) * stride
            if reach + dims[0] > _MLA_UINT_LIMIT:
                return None
        # Last, so that a launch which concatenates has asked the runtime nothing new.
        if rt.is_unsupported(text):
            return None
        return text
    except Exception:
        return None


def _launch_grid_ok(grid, expected):
    """Packet 105 B: a replacement template computes the FULL output from its descriptor;
    it may stand in for the compiled kernel only when the caller launched EXACTLY the
    program grid the kernel maps (unused axes 1). No grid / no contract -> not equivalent."""
    if grid is None or expected is None:
        return False
    try:
        g = tuple(int(x) for x in grid)
        e = tuple(int(x) for x in expected)
    except (TypeError, ValueError):
        return False
    return len(g) == 3 and len(e) == 3 and g == e


def _dispatch_mla(
    rt, descriptor, kargs, *, grid=None, launch_exit_hook=None, launch_metadata=None, submission_state=None
):
    """MLA (nope/rope) dispatch: concat the split QK tensors and run the qk=head_dim /
    v=v_head_dim kernel. descriptor = ('mla', msl, name, tg, q_nope, q_rope, k_nope,
    k_rope, v, out, Z, H, N) with the last 9 being indices into kargs. FAIL-CLOSED in the
    caller: a False here (non-MPS / bad shape / error) makes the driver refuse, since the
    qk=head_dim kernel's ABI differs from the @jit kernel's (the host path would mis-run)."""
    _submission = submission_state if submission_state is not None else SubmissionState()
    try:
        import torch

        # Packet 107: the source kernel's semantics are its POINTERS plus its explicit scalar
        # STRIDES and compile-time widths — never a host tensor's shape or .stride(). The
        # descriptor carries the source ABI ([12..16]); this dispatch resolves it from kargs,
        # proves the host tensors can hold exactly those views, builds them with
        # ``as_strided`` (Q/K parts, then a contiguous concat of exactly DN + DR values per
        # logical row) and hands V / Out to the template with the SOURCE strides.
        if len(descriptor) < 17:
            return False  # a descriptor without the source ABI is not provably equivalent
        msl, name, tg = descriptor[1], descriptor[2], int(descriptor[3])
        qn_i, qr_i, kn_i, kr_i, v_i, o_i = descriptor[4:10]
        z_ref, h_ref, n_ref, src_bm = descriptor[10], descriptor[11], descriptor[12], descriptor[13]
        dims, srefs, elems = descriptor[14], descriptor[15], descriptor[16]
        if msl is None or not name or rt.is_unsupported(msl):
            return False
        if src_bm != 32:
            return False  # the emitted template is fixed at BLOCK_M = 32 (packet 107 §4)
        DN, DR, DV = (int(x) for x in dims)
        if DN <= 0 or DR <= 0 or DV <= 0:
            return False

        def _res(ref):
            """A source scalar: a kernel-arg index into kargs, or the folded constant 1."""
            if ref == "c1":
                return 1
            if isinstance(ref, bool) or not isinstance(ref, int) or ref < 0 or ref >= len(kargs):
                return None
            val = kargs[ref]
            if hasattr(val, "data_ptr"):
                return None  # a pointer where a scalar was expected
            return int(val)

        Z, H, N = _res(z_ref), _res(h_ref), _res(n_ref)
        if None in (Z, H, N) or Z <= 0 or H <= 0 or N <= 0:
            return False
        n_qb = (N + 31) // 32
        if not _launch_grid_ok(grid, (n_qb, Z * H, 1)):
            return False
        # Packet 109 A: the template declares ONE pointer type for Q/K/V/Out — all six roles
        # must share it (f16 or f32; the template has no bf16 variant), and each host
        # tensor must carry exactly that dtype.
        _dt = {
            "f16": torch.float16,
            "fp16": torch.float16,
            "half": torch.float16,
            "f32": torch.float32,
            "fp32": torch.float32,
            "float": torch.float32,
        }
        if len(elems) != 6 or len({_dt.get(str(e)) for e in elems}) != 1 or _dt.get(str(elems[0])) is None:
            return False
        roles = (
            ("q", qn_i, DN),
            ("q_rope", qr_i, DR),
            ("k", kn_i, DN),
            ("k_rope", kr_i, DR),
            ("v", v_i, DV),
            ("out", o_i, DV),
        )
        views = {}
        for (role, idx, last), elem in zip(roles, elems):
            t = kargs[idx] if 0 <= int(idx) < len(kargs) else None
            want = _dt.get(str(elem))
            if (
                t is None
                or want is None
                or not hasattr(t, "data_ptr")
                or not str(getattr(t, "device", "")).startswith("mps")
            ):
                return False
            if t.dtype != want:
                return False
            refs = srefs[role]
            st = _mla_builtin_strides(kargs, refs)
            if st is None:
                st = tuple(_res(r) for r in refs)
            if len(st) != 4 or any(s is None or s < 0 for s in st):
                return False
            shape = (Z, H, N, last)
            # the logical view must lie inside the tensor's storage from its data pointer
            reach = sum((d - 1) * s for d, s in zip(shape, st)) + 1
            cap = t.untyped_storage().nbytes() // t.element_size() - t.storage_offset()
            if reach > cap:
                return False
            views[role] = (torch.as_strided(t, shape, st), st, t)
        v_t, v_st = views["v"][2], views["v"][1]
        o_t, o_st = views["out"][2], views["out"][1]
        lib = None
        direct_msl = _mla_direct_inputs(rt, torch, descriptor, (DN, DR, DV), (Z, H, N), views)
        if direct_msl is not None:
            # Nothing has been submitted yet: a direct kernel that will not build is set
            # aside and this launch concatenates, as every later one will.
            try:
                lib = rt.get_library(direct_msl)
            except Exception:
                lib = None
                try:
                    rt.mark_unsupported(direct_msl)
                except Exception:
                    pass
        if lib is not None:
            (_, q_st, q_t), (_, qr_st, qr_t) = views["q"], views["q_rope"]
            (_, k_st, k_t), (_, kr_st, kr_t) = views["k"], views["k_rope"]
            buffers = (
                [q_t, k_t, v_t, o_t]
                + [*q_st[:3], qr_t, *k_st[:3], kr_t]
                + list(v_st)
                + list(o_st)
                + [Z, H, N, *qr_st[:3], *kr_st[:3]]
            )
        else:
            # exactly DN + DR values per logical row, from the source views
            q = torch.cat([views["q"][0], views["q_rope"][0]], dim=-1).contiguous()
            k = torch.cat([views["k"][0], views["k_rope"][0]], dim=-1).contiguous()
            buffers = [q, k, v_t, o_t] + list(q.stride()) + list(k.stride()) + list(v_st) + list(o_st) + [Z, H, N]
            lib = rt.get_library(msl)
        _submission.begin()
        rt.dispatch(lib, name, buffers, threads=(n_qb * tg, Z * H, 1), group_size=(tg, 1, 1))
        if launch_exit_hook:
            launch_exit_hook(launch_metadata)
        return True
    except Exception as _error:
        _submission.reraise_if_attempted(_error)
        try:
            rt.mark_unsupported(descriptor[1])
        except Exception as _error:
            _submission.reraise_if_attempted(_error)
            pass
        return False


def dispatch_flash_attention(
    rt,
    descriptor,
    kernel_name,
    kargs,
    gridX,
    gridY,
    gridZ,
    *,
    launch_exit_hook=None,
    launch_metadata=None,
    submission_state=None,
):
    _submission = submission_state if submission_state is not None else SubmissionState()
    try:
        if isinstance(descriptor, (tuple, list)) and len(descriptor) >= 10 and descriptor[0] == "mla":
            return _dispatch_mla(
                rt,
                descriptor,
                kargs,
                grid=(gridX, gridY, gridZ),
                launch_exit_hook=launch_exit_hook,
                launch_metadata=launch_metadata,
                submission_state=_submission,
            )
        if not (isinstance(descriptor, (tuple, list)) and len(descriptor) >= 3 and descriptor[0] == "flash_attention"):
            return False
        msl = descriptor[1]
        tg = int(descriptor[2])
        if msl is None or not kernel_name or rt.is_unsupported(msl):
            return False
        gx, gy, gz = int(gridX), int(gridY), int(gridZ)
        if gx <= 0 or gy <= 0 or gz <= 0 or tg <= 0:
            return False

        lib = rt.get_library(msl)
        # >31 args -> the emitted MSL packs its overflow SCALARS into one buffer after
        # the pointers (issue #4.7); pack the dispatch args to match (the biased 3-D
        # backward kernels have ~40 args). <=31 -> positional, unchanged.
        from triton_msl.backend.driver import _pack_overflow_scalars, _MAX_METAL_BUFFERS

        _dk = _pack_overflow_scalars(kargs) if len(kargs) > _MAX_METAL_BUFFERS else kargs
        # Native 2-D/3-D grid: gx*gy*gz threadgroups, tg threads each (in x).
        # threadgroup_position_in_grid -> (q_block, zh, 0); thread_index -> 0..tg-1.
        _submission.begin()
        rt.dispatch(lib, kernel_name, _dk, threads=(gx * tg, gy, gz), group_size=(tg, 1, 1))
        if launch_exit_hook:
            launch_exit_hook(launch_metadata)
        return True
    except Exception as _error:
        _submission.reraise_if_attempted(_error)
        try:
            rt.mark_unsupported(descriptor[1])
        except Exception as _error:
            _submission.reraise_if_attempted(_error)
            pass
        return False
