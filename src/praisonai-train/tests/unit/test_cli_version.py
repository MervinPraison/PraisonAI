"""``praisonai-train --version`` reports the installed train version (#7464)."""

import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from praisonai_train._version import __version__
from praisonai_train.cli.app import app


@pytest.mark.parametrize("flag", ["--version", "-V"])
def test_version_flag_prints_version(flag):
    result = CliRunner().invoke(app, [flag])
    assert result.exit_code == 0, result.output
    assert result.output.strip() == f"praisonai-train {__version__}"


def test_help_describes_version_flag():
    runner = CliRunner(env={"NO_COLOR": "1", "FORCE_COLOR": None})
    result = runner.invoke(app, ["--help"], color=False)
    assert result.exit_code == 0, result.output
    assert "--version" in result.output


def test_version_matches_pyproject():
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    match = re.search(r'(?m)^version = "([^"]+)"', pyproject.read_text(encoding="utf-8"))
    assert match and match.group(1) == __version__
