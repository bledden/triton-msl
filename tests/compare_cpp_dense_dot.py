"""Compare two independently dispatched dot implementations in one installed environment."""

import argparse
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys


def run_route(route, out):
    import triton
    import triton_msl
    from triton_msl import _triton_msl_cpp
    from pytest import MonkeyPatch
    from test_cpp_dense_dot_execution import run_comparison_cell

    records = {}
    for shape in itertools.product((16, 32), repeat=3):
        for device in ("cpu", "mps"):
            key = f"{shape[0]}x{shape[1]}x{shape[2]}-{device}"
            with MonkeyPatch.context() as patch:
                rows = run_comparison_cell(route, shape, device, patch)
            records[key] = [{k: v for k, v in row.items() if k != "output"} for row in rows]
    out.write_text(json.dumps(records, indent=2) + "\n")
    origins = {mod.__name__: str(Path(mod.__file__).resolve()) for mod in (triton, triton_msl, _triton_msl_cpp)}
    (out.parent / "origins.json").write_text(json.dumps(origins, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="a new results directory")
    parser.add_argument("--worker", choices=("msl", "cpp"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.directory.resolve()
    if args.worker:
        run_route(args.worker, root / "outputs.json")
        return
    root.mkdir(parents=True, exist_ok=False)
    results = {}
    for route in ("msl", "cpp"):
        lane = root / route
        lane.mkdir()
        env = dict(
            os.environ,
            TRITON_CACHE_DIR=str(lane / "triton-cache"),
            TRITON_MSL_CACHE_DIR=str(lane / "metal-cache"),
            TRITON_MSL_COMPILE_SHADER="0",
            TRITON_MSL_USE_CPP=str(int(route == "cpp")),
            TRITON_MSL_FORCE_PYTHON=str(int(route == "msl")),
        )
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), str(lane), "--worker", route], check=True, env=env
        )
        results[route] = json.loads((lane / "outputs.json").read_text())
    assert results["msl"].keys() == results["cpp"].keys() and len(results["cpp"]) == 16
    for case, cpp in results["cpp"].items():
        msl = results["msl"][case]
        assert cpp[0]["sha256"] == msl[0]["sha256"]  # Integer-valued case is exact.
        assert cpp[0]["binary"] != msl[0]["binary"]
    print("All 16 shape and placement pairs met the independent numerical and dispatch checks.")


if __name__ == "__main__":
    main()
