"""CPU-only structural controls for the optional native dense-dot lowering."""

from pathlib import Path

import pytest
import triton  # noqa: F401

cpp = pytest.importorskip("triton_msl._triton_msl_cpp")
TTGIR = (Path(__file__).parent / "fixtures" / "cpp_dense_dot_16x32x16.ttgir").read_text()
STORE = "tt.store %3, %5 : tensor<16x32x!tt.ptr<f32>, #blocked1>"


def test_rectangular_lowering_uses_full_k_without_tensor_layout_aliasing():
    assert cpp.dense_dot_shape(TTGIR) == (16, 32, 16)
    ir = cpp.lower_dense_dot(TTGIR, 2, 8, 4, 0)
    assert ir.count("fmul float") == ir.count("fadd float") == 16
    assert ir.count("store float") == 1
    assert "air.thread_position_in_threadgroup" in ir
    assert "air.compile.fast_math_enable" not in ir


@pytest.mark.parametrize(
    ("original", "replacement"),
    [
        ("dense<16>", "dense<17>"),
        ("}\n}", "}\n}\x00trailing"),
        ("dense<32>", "dense<31>"),
        ("tt.splat %A", "tt.splat %B"),
        ("tt.splat %C", "tt.splat %A"),
        ("dense<0.000000e+00>", "dense<-0.000000e+00>"),
        ("dense<0.000000e+00>", "dense<1.000000e+00>"),
        ("%b_25, %cst :", "%b_25, %cst, inputPrecision = tf32 :"),
        ("tt.load %a_12 :", "tt.load %a_12 {isVolatile = true} :"),
        ("tt.load %a_12 :", "tt.load %a_12 cacheModifier = ca :"),
        ("end = 16 : i32, start = 0 : i32", "end = 17 : i32, start = 1 : i32"),
        (STORE, STORE + "\n    " + STORE),
        ("tt.return", "%unused = arith.constant 17 : i32\n    tt.return"),
        (
            STORE,
            "%mask = arith.constant dense<false> : tensor<16x32xi1, #blocked1>\n    "
            + STORE.replace("%5 :", "%5, %mask :"),
        ),
    ],
)
def test_preflight_and_lowerer_agree_on_unsupported_graphs(original, replacement):
    assert original in TTGIR
    changed = TTGIR.replace(original, replacement, 1)
    assert cpp.dense_dot_shape(changed) is None
    with pytest.raises(ValueError, match="unsupported dense dot"):
        cpp.lower_dense_dot(changed, 2, 8, 4, 0)
