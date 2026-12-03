# Experimental C++ route

The default compiler is Python/MSL. `TRITON_MSL_USE_CPP=1` requests an **unaudited
development route** through C++ MLIR → LLVM → Metal. `TRITON_MSL_FORCE_PYTHON=1`
overrides it. A one-time warning accompanies the first C++ lowering attempt;
the Python/MSL campaign's correctness proofs do not certify C++-generated binaries.

Successful final compilation records `metadata.binary_route` as `cpp` or `msl`.
`metadata.cpp_fallback_reason` records why a requested C++ route was unavailable,
refused or failed, or is `None` for a successful C++ compilation/default MSL route.
Fallback emits a warning even without `TRITON_MSL_CPP_TRACE=1`; that debug flag
can additionally show the full exception traceback. Failed C++ compilation does
not overwrite the MSL block size before fallback.

These fields identify the produced binary. Some launch paths can instead execute
separately generated MSL. The dedicated dense dot binds its loaded pipeline and
binary digest and dispatches it directly.

## Single-program IEEE float32 dot

With a matching optional native compiler installed, the C++ route accepts a
row-major `C = A @ B` with one program, three fp32 pointers, a zero accumulator
and tile dimensions M, N and K each equal to 16 or 32. It checks the complete
TritonGPU IR function, including pointer roles, strides, memory effects and dot
precision. Each Metal thread computes one output cell from all K terms. The
runtime checks grid, pipeline thread limit, buffer extents, contiguous views and
output overlap before dispatch. The inputs may share storage. Both operands and
the output tile are staged privately. Only the addressed output cells are copied
back on success. An inference output requires inference mode at launch.

To install the optional native compiler, use a matched **extension-enabled Triton
source build** and its LLVM/MLIR dependencies. Set `TRITON_ROOT` and `TRITON_BUILD`
to its source and build directories. Install CMake, pybind11 and the package's
build dependencies in that environment, then build from the triton-msl 0.4.0
source or unpacked source distribution.

```sh
TRITON_MSL_BUILD_CPP=1 python -m pip wheel --no-cache-dir --no-build-isolation --no-deps . -w dist-cpp
python -m pip install --no-deps --force-reinstall dist-cpp/*.whl
python -c 'import triton; from triton_msl import _triton_msl_cpp'
```

The build switch packages the compiler module in the wheel. The independent
runtime switch `TRITON_MSL_USE_CPP=1` selects it. The regular wheels retain
the MSL default. The three optional host-side helpers have separate build flags.
The optional wheel's macOS tag accounts for both the module and the linked Triton library. A stock Triton wheel can lack the native symbols required to load the C++ module.

With the development test dependencies installed, run the following from the
matching triton-msl checkout under the project GPU lease. Supply a new output
directory. The comparison starts two processes, verifies the dispatched binary,
and checks both against the same numerical reference.

```sh
python tests/compare_cpp_dense_dot.py dot-comparison
```

Other dot graphs, including program-ID addressing, transposed loads, masks,
epilogues and loop-carried accumulators, keep their existing MSL routing or
refusal. A larger runtime grid for an already compiled single-tile C++ kernel
is refused before dispatch. This implementation carries no performance claim.

## Text-rewrite boundary

The legacy operation census and annotation rewrites accept custom MLIR assembly.
They decline generic quoted operations and scalar loads before invoking that
lowering. A refused ordinary compile can still use its independently produced
MSL. The dedicated dot recognizer parses the original MLIR and checks the
operation graph before admitting a tile.

The numerical comparison covers the eight declared fp32 tile shapes. Other
experimental compiler families, toolchains, devices and end-to-end performance
require their own evidence.
