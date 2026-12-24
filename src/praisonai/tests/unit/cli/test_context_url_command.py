"""``praisonai context --url X --goal Y`` must reach the context engineering agent.

The Typer ``context`` group shadowed the legacy command that implements this
usage, so it failed with "No such option: --url".
"""

import sys
from unittest.mock import Mock

import pytest

pytest.importorskip("typer.testing")

import praisonaiagents
from praisonai.__main__ import main

URL = "https://github.com/owner/repo"


@pytest.fixture
def agent(monkeypatch):
    agent = Mock()
    agent.return_value.start.return_value = "THE PRP"
    monkeypatch.setitem(praisonaiagents.__dict__, "ContextAgent", agent)
    return agent


def _run(monkeypatch, *argv):
    # The legacy parser skips subcommands while this is set.
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(sys, "argv", ["praisonai", "context", *argv])
    with pytest.raises(SystemExit) as exc:
        main()
    return exc.value.code or 0


@pytest.mark.parametrize("extra, auto_analyze", [([], False), (["--auto-analyze"], True)])
def test_url_and_goal_run_the_context_agent(monkeypatch, capsys, agent, extra, auto_analyze):
    assert _run(monkeypatch, "--url", URL, "--goal", "add -auth", *extra) == 0

    assert agent.call_args.kwargs["auto_analyze"] is auto_analyze
    agent.return_value.start.assert_called_once_with(f"{URL} add -auth")
    assert "THE PRP" in capsys.readouterr().out


def test_goal_may_start_with_dashes(monkeypatch, agent):
    assert _run(monkeypatch, "--url", URL, "--goal=--dry-run should skip writes") == 0
    agent.return_value.start.assert_called_once_with(f"{URL} --dry-run should skip writes")


def test_agent_failure_exits_non_zero(monkeypatch, agent):
    agent.return_value.start.side_effect = RuntimeError("boom")
    assert _run(monkeypatch, "--url", URL, "--goal", "add auth") == 1


@pytest.mark.parametrize("argv, missing", [
    (["--url", URL], "--goal is required"),
    (["--goal", "add auth"], "--url is required"),
    (["--auto-analyze"], "--url is required"),
])
def test_missing_option_is_named(monkeypatch, capsys, agent, argv, missing):
    assert _run(monkeypatch, *argv) == 1
    assert missing in capsys.readouterr().out
    agent.assert_not_called()


@pytest.mark.parametrize("argv, code, expected", [
    (["stats", "--json"], 0, '"timing"'),
    (["show"], 1, "process-local"),
    ([], 2, "Missing command"),
    (["--url", URL, "stats"], 2, "cannot be combined"),
    (["--url", URL, "--goal", "--auto-analyze"], 2, "requires an argument"),
    (["--url", "--goal=add tests"], 2, "requires an argument"),
])
def test_subcommands_do_not_start_the_agent(monkeypatch, capsys, agent, argv, code, expected):
    assert _run(monkeypatch, *argv) == code
    captured = capsys.readouterr()
    assert expected in captured.out + captured.err
    agent.assert_not_called()


def test_repository_status_lines_stay_generic(monkeypatch, capsys):
    from praisonaiagents.agent.context_agent import ContextAgent

    value = "ghp_" + "Ab3" * 12
    reply = Mock(status_code=200)
    reply.json.return_value = {"login": "octo-user"}
    monkeypatch.setenv("GITHUB_TOKEN", value)
    monkeypatch.setattr("requests.get", Mock(return_value=reply))
    monkeypatch.setitem(sys.modules, "gitingest", Mock(ingest=Mock(return_value=("summary", "tree", "code"))))

    ContextAgent._get_repository_sample_content(Mock(), URL, "")

    printed = capsys.readouterr().out
    assert "Token is valid" in printed
    assert value[:8] not in printed
    assert value[-4:] not in printed
    assert "octo-user" not in printed
