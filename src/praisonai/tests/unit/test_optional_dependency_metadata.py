"""Regression tests for installable wrapper extras."""

from pathlib import Path

import toml


PYPROJECT = Path(__file__).parents[2] / "pyproject.toml"


def test_google_adk_extra_avoids_legacy_frameworks_adk_pin():
    metadata = toml.loads(PYPROJECT.read_text(encoding="utf-8"))
    requirements = metadata["project"]["optional-dependencies"]["google-adk"]

    assert "praisonai-frameworks>=0.1.8" in requirements
    assert "google-adk[extensions]>=2.5,<3" in requirements
    assert not any(
        requirement.startswith("praisonai-frameworks[google-adk]")
        for requirement in requirements
    )


def test_diagram_renderer_is_opt_in():
    project = toml.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]

    assert project["optional-dependencies"]["diagram"] == ["aidiagram>=0.2.5,<0.3"]
    assert not any(requirement.startswith("aidiagram") for requirement in project["dependencies"])


def test_ag2_extra_stays_below_the_release_without_an_autogen_module():
    extras = toml.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]["optional-dependencies"]

    assert "ag2>=0.11.0,<1" in extras["ag2"]
