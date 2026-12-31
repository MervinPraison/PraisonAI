"""Verify all declared chromadb dependency constraints require >=1.0.9."""

import sys
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


PKG_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PKG_ROOT.parent
MIN_CHROMADB = Version("1.0.9")
REJECTED_VERSIONS = (Version("0.5.23"), Version("1.0.0"), Version("1.0.8"))


def _iter_pyproject_chromadb_reqs(pyproject_path: Path):
    project = tomllib.loads(pyproject_path.read_text(encoding="utf-8")).get("project", {})
    for dep in project.get("dependencies", []):
        req = Requirement(dep)
        if req.name.lower() == "chromadb":
            yield "dependencies", dep, req
    for extra, deps in project.get("optional-dependencies", {}).items():
        for dep in deps:
            req = Requirement(dep)
            if req.name.lower() == "chromadb":
                yield f"optional-dependencies.{extra}", dep, req


def test_pyproject_chromadb_constraints_require_at_least_1_0_9():
    pyprojects = sorted(SRC_ROOT.glob("praisonai*/pyproject.toml"))
    core_pyproject = PKG_ROOT / "pyproject.toml"
    if core_pyproject not in pyprojects:
        pyprojects = [core_pyproject]

    found_core_extras = set()
    failures = []

    for pyproject_path in pyprojects:
        for location, raw, req in _iter_pyproject_chromadb_reqs(pyproject_path):
            if pyproject_path == core_pyproject and location.startswith("optional-dependencies."):
                found_core_extras.add(location.split(".", 1)[1])
            for rejected in REJECTED_VERSIONS:
                if rejected in req.specifier:
                    failures.append(
                        f"{pyproject_path.relative_to(SRC_ROOT)} [{location}]: "
                        f"{raw!r} accepts chromadb {rejected} (< {MIN_CHROMADB})"
                    )
            if MIN_CHROMADB not in req.specifier:
                failures.append(
                    f"{pyproject_path.relative_to(SRC_ROOT)} [{location}]: "
                    f"{raw!r} does not accept chromadb {MIN_CHROMADB}"
                )

    assert {"memory", "knowledge", "graph"} <= found_core_extras
    assert failures == []


def test_requirements_txt_chromadb_requires_at_least_1_0_9():
    req_file = PKG_ROOT / "requirements.txt"
    if not req_file.exists():
        return

    found = []
    failures = []
    for lineno, line in enumerate(req_file.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.split("#", 1)[0].strip()
        if not stripped:
            continue
        req = Requirement(stripped)
        if req.name.lower() != "chromadb":
            continue
        found.append(stripped)
        for rejected in REJECTED_VERSIONS:
            if rejected in req.specifier:
                failures.append(
                    f"requirements.txt:{lineno}: {stripped!r} accepts chromadb {rejected} (< {MIN_CHROMADB})"
                )
        if MIN_CHROMADB not in req.specifier:
            failures.append(
                f"requirements.txt:{lineno}: {stripped!r} does not accept chromadb {MIN_CHROMADB}"
            )

    assert found, "expected chromadb constraint in requirements.txt"
    assert failures == []
