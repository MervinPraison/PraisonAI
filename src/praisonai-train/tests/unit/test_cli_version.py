"""``praisonai-train --version`` reports the installed train version (#7464)."""

import pytest

from praisonai_train import __main__ as entry
from praisonai_train._version import __version__


@pytest.mark.parametrize("flag", ["--version", "-V"])
def test_version_flag_prints_version(flag, capsys):
    entry.main([flag])
    assert capsys.readouterr().out.strip() == f"praisonai-train {__version__}"


def test_version_matches_pyproject():
    import pathlib
    import re

    pyproject = pathlib.Path(__file__).resolve().parents[2] / "pyproject.toml"
    match = re.search(r'(?m)^version = "([^"]+)"', pyproject.read_text())
    assert match and match.group(1) == __version__
