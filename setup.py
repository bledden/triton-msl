"""Optional host accelerators; both Python implementations remain available.

This helper uses the regular CPython ABI, not abi3. A failed requested/native
build is an error, never a quietly substituted pure-Python artifact.
"""
import os
import platform
import sys
import sysconfig

from setuptools import Extension, setup


def validation_extension_enabled(mode, implementation, version, system, machine, gil_disabled):
    if mode not in ("auto", "0", "1"):
        raise ValueError("TRITON_MSL_BUILD_VALIDATION_NATIVE must be auto, 0 or 1")
    supported = (implementation == "cpython" and (3, 13) <= tuple(version) < (3, 15)
                 and system == "darwin" and machine == "arm64" and not gil_disabled)
    if mode == "1" and not supported:
        raise RuntimeError("native validation build requires GIL-enabled CPython 3.13/3.14 on macOS arm64")
    return supported and mode != "0"



def packed_extension_enabled(mode, implementation, version, system, machine, gil_disabled):
    if mode not in ("auto", "0", "1"):
        raise ValueError("TRITON_MSL_BUILD_PACKED_NATIVE must be auto, 0 or 1")
    supported = (implementation == "cpython" and (3, 13) <= tuple(version) < (3, 15)
                 and system == "darwin" and machine == "arm64" and not gil_disabled)
    if mode == "1" and not supported:
        raise RuntimeError("native packed-copy build requires GIL-enabled CPython 3.13/3.14 on macOS arm64")
    return supported and mode != "0"


def binder_extension_enabled(mode, implementation, version, system, machine, gil_disabled):
    if mode not in ("auto", "0", "1"):
        raise ValueError("TRITON_MSL_BUILD_BINDER_NATIVE must be auto, 0 or 1")
    supported = (implementation == "cpython" and (3, 14) <= tuple(version) < (3, 15)
                 and system == "darwin" and machine == "arm64" and not gil_disabled)
    if mode == "1" and not supported:
        raise RuntimeError("native binder build requires GIL-enabled CPython 3.14 on macOS arm64")
    return supported and mode != "0"


def extension_default_mode(name, validation_mode):
    # A pure build stays pure. A requested 3.13 validation/packed build must not
    # turn into a forced, unsupported 3.14-only binder build. Explicit binder
    # requests are still validated independently by binder_extension_enabled.
    if name == "_binder_native":
        return "0" if validation_mode == "0" else "auto"
    return validation_mode


platform_args = (
    sys.implementation.name, sys.version_info[:2], sys.platform, platform.machine(),
    bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
)
validation_mode = os.environ.get("TRITON_MSL_BUILD_VALIDATION_NATIVE", "auto")
extensions = []
host_helpers = (
    ("_validation_native", "TRITON_MSL_BUILD_VALIDATION_NATIVE", validation_extension_enabled),
    ("_packed_native", "TRITON_MSL_BUILD_PACKED_NATIVE", packed_extension_enabled),
    ("_binder_native", "TRITON_MSL_BUILD_BINDER_NATIVE", binder_extension_enabled),
)
for name, variable, select in host_helpers:
    default_mode = extension_default_mode(name, validation_mode)
    if select(os.environ.get(variable, default_mode), *platform_args):
        extensions.append(Extension(
            "triton_msl.backend." + name,
            sources=["triton_msl/backend/" + name + ".c"],
            # Inherited -g records absolute temporary build paths in Mach-O
            # debug maps. Keep symbols, without path-dependent debug maps.
            extra_compile_args=["-O3", "-Wall", "-Wextra", "-g0"],
        ))
# The packaged C++ path requires a separately built, ABI-matched Triton/LLVM.
# It is explicitly selected so regular sdist and wheel consumers need no CMake.
cpp_mode = os.environ.get("TRITON_MSL_BUILD_CPP", "0")
if cpp_mode not in ("0", "1"):
    raise ValueError("TRITON_MSL_BUILD_CPP must be 0 or 1")
build_options = {}
if cpp_mode == "1":
    if sys.implementation.name != "cpython" or sys.platform != "darwin" or platform.machine() != "arm64":
        raise RuntimeError("TRITON_MSL_BUILD_CPP=1 requires CPython on macOS arm64")
    import re
    import subprocess
    from pathlib import Path

    from setuptools.command.bdist_wheel import bdist_wheel
    from setuptools.command.build_ext import build_ext

    class MetalBuildExt(build_ext):
        def build_extension(self, ext):
            if ext.name != "triton_msl._triton_msl_cpp":
                return super().build_extension(ext)
            source = Path(__file__).resolve().parent / "triton_msl" / "csrc"
            target = Path(self.get_ext_fullpath(ext.name)).resolve()
            build = Path(self.build_temp).resolve() / "cpp"
            config = "Debug" if self.debug else "Release"
            subprocess.run(
                ["cmake", "-S", str(source), "-B", str(build),
                 f"-DPython_EXECUTABLE={sys.executable}", f"-DCMAKE_BUILD_TYPE={config}",
                 f"-DTRITON_MSL_WHEEL_OUTPUT={target.parent}"],
                check=True,
            )
            subprocess.run(["cmake", "--build", str(build), "--config", config, "--target", "_triton_msl_cpp"],
                           check=True)
            if not target.is_file():
                raise RuntimeError(f"CMake failed to produce the requested Python extension {target}")

    class MetalWheel(bdist_wheel):
        def finalize_options(self):
            # Wheel build tags keep opt-in builds and all host-helper selections
            # distinct within the same distribution, version and platform.
            names = {ext.name for ext in self.distribution.ext_modules}
            bits = "".join("1" if "triton_msl.backend." + name in names else "0"
                           for name, _, _ in host_helpers)
            self.build_number = f"{self.build_number or '1'}cpp{bits}"
            super().finalize_options()

        def get_tag(self):
            impl, abi, base = super().get_tag()
            build = self.get_finalized_command("build_ext")
            provider = (Path(build.build_temp) / "cpp" / "wheel-provider.txt").read_text().strip()
            platform_tag = re.fullmatch(r"macosx_(\d+)_(\d+)_(?:arm64|universal2)", base)
            if not platform_tag:
                raise RuntimeError(f"unsupported C++ wheel platform tag: {base}")
            minimum = (int(platform_tag[1]), int(platform_tag[2]), 0)
            # setuptools rounds post-11 Mach-O minor deployment targets down to
            # major. A binary requiring 15.6 must not claim to run on 15.0.
            for path in [provider, *(build.get_ext_fullpath(ext.name) for ext in self.distribution.ext_modules)]:
                commands = subprocess.check_output(["/usr/bin/otool", "-arch", "arm64", "-l", path], text=True)
                versions = re.findall(r"cmd LC_BUILD_VERSION\s+cmdsize \d+\s+platform (?:1|macos)\s+minos ([\d.]+)",
                                      commands, re.IGNORECASE)
                if len(versions) != 1:
                    raise RuntimeError(f"cannot establish macOS arm64 deployment target for {path}")
                parts = tuple(map(int, versions[0].split(".")))
                minimum = max(minimum, (*parts, 0, 0)[:3])
            major = minimum[0] + int(any(minimum[1:]))
            return impl, abi, f"macosx_{major}_0_arm64"

    # The two platform variants must not reuse build_lib from each other or
    # from an ordinary build, including incremental builds in one checkout.
    flavor = "-".join(ext.name.rsplit(".", 1)[-1] for ext in extensions) or "python"
    build_options = {"cmdclass": {"build_ext": MetalBuildExt, "bdist_wheel": MetalWheel},
                     "options": {"build": {"build_base": f"build/cpp-{flavor}"}}}
    extensions.append(Extension("triton_msl._triton_msl_cpp", sources=[]))
setup(ext_modules=extensions, **build_options)
