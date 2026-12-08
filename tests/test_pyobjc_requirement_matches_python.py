"""The declared PyObjC floor: 13.0 where it can be installed, 10.0 on Python 3.10. Device-free."""

from pathlib import Path

import pytest

tomllib = pytest.importorskip("tomllib")
markers = pytest.importorskip("packaging.requirements")

FRAMEWORKS = {
    "pyobjc-core",
    "pyobjc-framework-metal",
    "pyobjc-framework-metalperformanceshaders",
    "pyobjc-framework-cocoa",
}


def floors(python_version, platform="darwin"):
    project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())["project"]
    environment = {"sys_platform": platform, "python_version": python_version}
    selected = {}
    for text in project["dependencies"]:
        requirement = markers.Requirement(text)
        if requirement.marker is None or requirement.marker.evaluate(environment):
            name = requirement.name.lower()
            assert name not in selected, f"{name} is required twice on Python {python_version}"
            selected[name] = str(requirement.specifier)
    return selected


@pytest.mark.parametrize("python_version", ["3.11", "3.12", "3.13", "3.14", "3.15"])
def test_python_that_can_install_the_fixed_bridge_requires_it(python_version):
    assert floors(python_version) == dict.fromkeys(FRAMEWORKS, ">=13.0")


def test_python_3_10_keeps_a_bridge_it_can_install():
    assert floors("3.10") == dict.fromkeys(FRAMEWORKS, ">=10.0")


def test_no_pyobjc_requirement_off_macos():
    assert floors("3.12", platform="linux") == {}


def test_the_declared_python_floor_is_the_one_these_markers_cover():
    project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())["project"]
    assert project["requires-python"] == ">=3.10"
