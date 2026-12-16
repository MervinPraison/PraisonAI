"""`praisonai serve` missing-dependency hints name an extra that installs the server stack."""

import re
import sys
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

from praisonai.cli.features.serve import ServeHandler

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def test_serve_jobs_hint_names_extra_with_fastapi(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "praisonai.jobs", None)

    assert ServeHandler().cmd_jobs(["--port", "18765"]) == ServeHandler.EXIT_GENERAL_ERROR

    captured = capsys.readouterr()
    extra = re.search(r"pip install praisonai\[(\w+)\]", captured.out + captured.err).group(1)
    extras = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    assert any(dep.startswith("fastapi") for dep in extras[extra])
