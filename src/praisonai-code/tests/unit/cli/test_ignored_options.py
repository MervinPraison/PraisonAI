"""Options that a command accepts must do what their name says."""

import argparse
import os

import pytest
from click.testing import CliRunner

from praisonai_code.cli import app as app_module
from praisonai_code.cli.commands import chat as chat_module
from praisonai_code.cli.legacy import praison_ai as legacy


@pytest.fixture
def realtime_model(monkeypatch):
    # setenv first, so that monkeypatch also undoes what the code under test sets.
    monkeypatch.setenv("PRAISONAI_REALTIME_MODEL", "from-env")
    return lambda: os.environ["PRAISONAI_REALTIME_MODEL"]


@pytest.mark.parametrize(
    "argv, expected",
    [
        (["call", "--model", "gpt-realtime-mini"], "gpt-realtime-mini"),
        (["call", "--model=gpt-realtime-mini"], "gpt-realtime-mini"),
        # Not typed: a default meant for text models must not reach a voice call.
        (["call"], "from-env"),
    ],
)
def test_call_model_reaches_the_call_server(realtime_model, argv, expected):
    args = argparse.Namespace(public=False, port=8005, host="127.0.0.1", model="gpt-realtime-mini")

    # The call server has no --model option, so it is not forwarded as one.
    assert legacy._build_call_args(args, argv=argv) == []
    assert realtime_model() == expected


@pytest.mark.parametrize("verbose, output", [(True, "verbose"), (False, None)])
def test_profiled_chat_honours_verbose(monkeypatch, verbose, output):
    import praisonaiagents

    seen = {}

    class _Agent:
        def __init__(self, **config):
            seen.update(config)

        def start(self, prompt):
            return "ok"

    monkeypatch.setattr(praisonaiagents, "Agent", _Agent)
    chat_module._run_profiled_chat("hi", verbose=verbose)

    assert seen.get("output") == output


def test_app_does_not_claim_auto_reload(monkeypatch):
    class _AgentOS:
        def __init__(self, **kwargs):
            pass

        def serve(self):
            pass

    monkeypatch.setattr(
        "praisonai_code._wrapper_bridge.get_wrapper_attr", lambda module, name: _AgentOS
    )
    command = app_module.LazyCommandGroup()._get_app_command()

    result = CliRunner().invoke(command, ["--reload"])

    assert result.exit_code == 0, result.output
    assert "Auto-reload enabled" not in result.output
    assert "no effect" in result.output
    (reload_option,) = [p for p in command.params if p.name == "reload"]
    assert "no effect" in reload_option.help


def test_installed_app_command_does_not_promise_auto_reload():
    """With the wrapper installed, ``praisonai app`` is the wrapper's command."""
    wrapper_app = pytest.importorskip("praisonai.cli.commands.app")
    from typer.main import get_command

    command = get_command(wrapper_app.app)

    (reload_option,) = [p for p in command.params if p.name == "reload"]
    assert "no effect" in reload_option.help
    assert "auto-reload" not in command.help
