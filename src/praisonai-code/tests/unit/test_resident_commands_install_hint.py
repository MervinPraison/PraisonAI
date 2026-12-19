"""Issue #7856: resident commands stay discoverable when their package is missing.

Every command owned by a sibling package must appear in ``--help`` with a
``pip install`` hint, and invoking it must exit 1 with that hint (no traceback).
"""

import pytest
from typer.main import get_command
from typer.testing import CliRunner

from praisonai_code.cli import app as cli_app

_PROBES = [probe for _, probe, _ in cli_app._RESIDENT_OWNERS]


@pytest.fixture
def nothing_installed(monkeypatch):
    for probe in _PROBES:
        monkeypatch.setattr(cli_app, probe, lambda: False)


_CASES = [
    (name, package)
    for names, _, package in cli_app._RESIDENT_OWNERS
    for name in sorted(names)
    if name in cli_app._LAZY_COMMANDS or name in cli_app._DEPLOY_RESIDENT_COMMANDS
]
_CASES.extend((name, "praisonai") for name in ("standardise", "standardize"))


def test_every_resident_command_is_listed(nothing_installed):
    names = set(get_command(cli_app.app).list_commands(None))
    missing = sorted(name for name, _ in _CASES if name not in names)
    assert not missing


@pytest.mark.parametrize("name,package", _CASES)
def test_resident_command_without_package_is_install_hint(nothing_installed, name, package):
    cmd = get_command(cli_app.app).get_command(None, name)
    assert cmd is not None
    assert f"pip install {package}" in cmd.help

    result = CliRunner().invoke(cli_app.app, [name, "--help"])
    assert result.exit_code == 1
    assert f"pip install {package}" in result.output
    assert "Traceback" not in result.output


def test_help_output_shows_install_hints(nothing_installed):
    runner = CliRunner(env={"COLUMNS": "200", "NO_COLOR": "1"})
    result = runner.invoke(cli_app.app, ["--help"], color=False)
    assert result.exit_code == 0, result.output
    assert "pip install praisonai-bot" in result.output
    assert "pip install praisonai-deploy" in result.output


def test_standalone_app_keeps_its_existing_fallback(nothing_installed, monkeypatch):
    fallback = object()
    monkeypatch.setattr(cli_app.LazyCommandGroup, "_get_app_command", lambda self: fallback)
    group = get_command(cli_app.app)
    assert "app" not in group.list_commands(None)
    assert group._resolve_command(None, "app") is fallback
