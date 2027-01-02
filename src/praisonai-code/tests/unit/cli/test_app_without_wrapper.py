"""``praisonai app`` without the wrapper: options as documented, then the install hint."""
import sys
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

import praisonai_code._wrapper_bridge as bridge
from praisonai_code.cli import app as cli_app


@pytest.fixture
def no_wrapper(monkeypatch):
    def missing(name):
        raise ImportError(f"{name} requires the praisonai wrapper. {bridge._INSTALL_HINT}")

    monkeypatch.setattr(cli_app, "wrapper_available", lambda: False)
    monkeypatch.setattr(bridge, "import_wrapper_module", missing)


@pytest.mark.parametrize("options", [[], ["--config", "missing.yaml", "--reload", "-d", "-p", "1", "-n", "x"]])
def test_hint_and_exit_code(no_wrapper, options):
    result = CliRunner(env={"COLUMNS": "200"}).invoke(cli_app.app, ["app", *options])
    assert result.exit_code == 1
    assert result.output.split("\n")[:3] == [
        "Error importing AgentOS: praisonai requires the praisonai wrapper. "
        "Install the full wrapper: pip install praisonai",
        "Install with: pip install 'praisonai[api]'",
        "Aborted.",
    ]


def test_help_lists_the_options(no_wrapper):
    result = CliRunner(env={"COLUMNS": "200"}).invoke(cli_app.app, ["app", "--help"], color=False)
    assert result.exit_code == 0
    for option in ("--port", "--host", "--config", "--reload", "--debug", "--name"):
        assert option in result.output


def test_unloadable_wrapper_command_does_not_serve(monkeypatch):
    def agent_os(**kwargs):
        raise AssertionError("the stand-in must not start a server")

    monkeypatch.setattr(cli_app, "wrapper_available", lambda: True)
    monkeypatch.setitem(sys.modules, "praisonai.cli.commands.app", None)
    monkeypatch.setattr(bridge, "import_wrapper_module", lambda name: SimpleNamespace(AgentOS=agent_os))

    result = CliRunner(env={"COLUMNS": "200"}).invoke(cli_app.app, ["app", "--reload"])
    assert result.exit_code == 1
    assert result.output.split("\n")[:3] == [
        "Error importing AgentOS: the wrapper's app command cannot be loaded",
        "Install with: pip install 'praisonai[api]'",
        "Aborted.",
    ]
