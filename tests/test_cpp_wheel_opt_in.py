"""Optional C++ wheel build must invoke a source build and preserve ordinary wheel selection."""

from pathlib import Path
import runpy
import subprocess

import pytest
import setuptools
from setuptools.dist import Distribution

ROOT = Path(__file__).resolve().parents[1]


def configuration(monkeypatch, mode):
    for key in ("VALIDATION_NATIVE", "PACKED_NATIVE", "BINDER_NATIVE"):
        monkeypatch.setenv(f"TRITON_MSL_BUILD_{key}", "0")
    monkeypatch.setenv("TRITON_MSL_BUILD_CPP", mode)
    result = {}
    monkeypatch.setattr(setuptools, "setup", lambda **options: result.update(options))
    runpy.run_path(str(ROOT / "setup.py"))
    return result


def test_regular_wheel_has_no_cpp_build_step(monkeypatch):
    options = configuration(monkeypatch, "0")
    assert options == {"ext_modules": []}


def test_unknown_cpp_selection_refuses(monkeypatch):
    with pytest.raises(ValueError, match="TRITON_MSL_BUILD_CPP"):
        configuration(monkeypatch, "auto")


def test_missing_cpp_toolchain_fails_the_requested_build(monkeypatch, tmp_path):
    import platform
    import sys

    if sys.platform != "darwin" or platform.machine() != "arm64":
        pytest.skip("requires the optional target platform")
    options = configuration(monkeypatch, "1")
    (ext,) = options["ext_modules"]
    assert ext.name == "triton_msl._triton_msl_cpp"
    build = options["cmdclass"]["build_ext"](Distribution())
    build.build_temp = str(tmp_path / "temp")
    build.build_lib = str(tmp_path / "lib")
    attempts = []

    def missing(command, *, check):
        attempts.append(command)
        assert check
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", missing)
    with pytest.raises(subprocess.CalledProcessError):
        build.build_extension(ext)
    assert len(attempts) == 1
    assert attempts[0][:3] == ["cmake", "-S", str(ROOT / "triton_msl/csrc")]


@pytest.mark.parametrize("bits", ("000", "001", "010", "011", "100", "101", "110", "111"))
def test_optional_wheel_build_tag_encodes_the_helpers_actually_selected(monkeypatch, bits, tmp_path):
    import platform
    import sys

    if sys.platform != "darwin" or platform.machine() != "arm64":
        pytest.skip("requires the optional target platform")
    options = configuration(monkeypatch, "1")
    extensions = options["ext_modules"].copy()
    for name, bit in zip(("_validation_native", "_packed_native", "_binder_native"), bits):
        if bit == "1":
            extensions.append(setuptools.Extension(f"triton_msl.backend.{name}", []))
    distribution = Distribution({"name": "triton-msl", "version": "0.4.0", "ext_modules": extensions})
    command = options["cmdclass"]["bdist_wheel"](distribution)
    command.bdist_dir = str(tmp_path)
    command.dist_info_dir = str(tmp_path)
    command.ensure_finalized()
    assert command.wheel_dist_name == f"triton_msl-0.4.0-1cpp{bits}"
    assert command.build_number == f"1cpp{bits}"
