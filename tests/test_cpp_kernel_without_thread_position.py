"""A kernel that never reads its thread position must not take down the process on the C++ route.

The native lowering turns thread-position and grid-size reads into extra kernel
parameters. A kernel with none of those reads has no such parameters. The
compile is run in a child process because the defect this guards against ended
the process instead of raising.
"""

import json
import os
import subprocess
import sys
import textwrap

import pytest
import triton  # noqa: F401

from triton_msl.backend.compiler import MetalBackend


ONE_POINTER = """module attributes {"ttg.num-ctas" = 1 : i32,
  "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @no_position_one(%out: !tt.ptr<f32>) {
    %c = arith.constant 3.0 : f32
    tt.store %out, %c : !tt.ptr<f32>
    tt.return
  }
}"""

# Two parameters took a second way past the end: none was counted as the kernel's own.
POINTER_AND_INTEGER = """module attributes {"ttg.num-ctas" = 1 : i32,
  "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @no_position_two(%out: !tt.ptr<f32>, %a: i32) {
    %f = arith.sitofp %a : i32 to f32
    tt.store %out, %f : !tt.ptr<f32>
    tt.return
  }
}"""

# With three parameters the missing extra parameters were not read past the end;
# the last two real parameters were described as the thread position instead, and
# only Apple's compiler rejecting the unconverted parameter list stopped the kernel.
THREE_POINTERS = """module attributes {"ttg.num-ctas" = 1 : i32,
  "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @no_position_three(%a: !tt.ptr<f32>, %b: !tt.ptr<f32>, %c: !tt.ptr<f32>) {
    %x = arith.constant 1.0 : f32
    %y = arith.constant 2.0 : f32
    %z = arith.constant 3.0 : f32
    tt.store %a, %x : !tt.ptr<f32>
    tt.store %b, %y : !tt.ptr<f32>
    tt.store %c, %z : !tt.ptr<f32>
    tt.return
  }
}"""

CHILD = textwrap.dedent(
    """
    import json, sys, warnings
    import triton
    from triton.backends.compiler import GPUTarget

    warnings.simplefilter("ignore")
    kernel = triton.compile(sys.argv[1], target=GPUTarget("metal", "apple-m4", 32))
    meta = kernel.metadata
    print("RESULT " + json.dumps({"route": meta.binary_route, "reason": meta.cpp_fallback_reason}))
    """
)


@pytest.mark.parametrize(
    "text",
    [ONE_POINTER, POINTER_AND_INTEGER, THREE_POINTERS],
    ids=["one-pointer", "pointer-and-integer", "three-pointers"],
)
def test_a_kernel_with_no_thread_position_read_is_declined_not_crashed(tmp_path, text):
    if not MetalBackend._has_cpp_passes():
        pytest.skip("optional C++ extension unavailable")
    source = tmp_path / "kernel.ttgir"
    source.write_text(text)
    env = dict(os.environ)
    env.pop("TRITON_MSL_FORCE_PYTHON", None)
    env.update(
        TRITON_MSL_USE_CPP="1",
        TRITON_ALWAYS_COMPILE="1",
        TRITON_CACHE_DIR=str(tmp_path / "triton"),
        TRITON_MSL_CACHE_DIR=str(tmp_path / "msl"),
    )
    done = subprocess.run(
        [sys.executable, "-B", "-c", CHILD, str(source)], env=env, capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, f"compile ended with status {done.returncode}\n{done.stderr[-2000:]}"
    (line,) = [row for row in done.stdout.splitlines() if row.startswith("RESULT ")]
    result = json.loads(line[len("RESULT ") :])
    assert result["route"] == "msl"
    assert "thread position" in result["reason"]
