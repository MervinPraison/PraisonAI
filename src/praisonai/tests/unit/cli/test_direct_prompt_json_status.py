"""Legacy ``--output json`` status mirrors modern run -o json."""

from types import SimpleNamespace

import pytest

from praisonai.cli.legacy.direct_prompt import (
    _legacy_json_error_text,
    _legacy_json_terminal_status,
)


def test_autonomy_max_iterations_is_truncated_not_ok():
    agent = SimpleNamespace(last_stop_reason=None)
    result = SimpleNamespace(
        success=False,
        output="Max iterations reached",
        completion_reason="max_iterations",
    )
    assert _legacy_json_terminal_status(agent, result.output, result) == "truncated"


def test_provider_refusal_with_empty_output():
    agent = SimpleNamespace(last_stop_reason="refused")
    assert _legacy_json_terminal_status(agent, "", None) == "refused"


def test_nonempty_output_without_stop_is_ok():
    agent = SimpleNamespace(last_stop_reason=None)
    assert _legacy_json_terminal_status(agent, "hello", SimpleNamespace(success=True)) == "ok"


def test_json_error_redacts_credentials():
    text = _legacy_json_error_text(Exception("Bearer sk-live-abcdef1234567890"))
    assert "sk-live" not in text


@pytest.mark.parametrize(("stop_reason", "status"), [(None, "ok"), ("max_steps", "truncated")])
def test_legacy_verbose_json_keeps_stdout_machine_readable(
    monkeypatch, capsys, tmp_path, stop_reason, status
):
    import json
    import sys
    from unittest.mock import Mock

    import praisonaiagents
    from praisonai.cli.main import PraisonAI

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    args = ["praisonai", "-p", "describe", "--output", "json", "-v", "--no-rules", "--no-tools"]
    if stop_reason:
        args.append("--save")
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(PraisonAI, "read_stdin_if_available", lambda self: None)
    agent = Mock(last_stop_reason=stop_reason)
    agent.start.return_value = "answer"

    def create_agent(**options):
        if options["output"] == "verbose":
            print("SDK progress")
        return agent

    monkeypatch.setattr(praisonaiagents, "Agent", create_agent)
    if stop_reason:
        with pytest.raises(SystemExit) as exit_info:
            PraisonAI().run()
        assert exit_info.value.code == 2
    else:
        assert PraisonAI().run() == "answer"

    captured = capsys.readouterr()
    envelope = json.loads(captured.out)
    assert envelope["result"] == "answer"
    assert envelope["status"] == status
    if stop_reason:
        assert envelope["stop_reason"] == stop_reason
        assert "Output saved to:" in captured.err
        saved, = (tmp_path / "output" / "prompts").glob("*.md")
        assert "# Output\n\nanswer\n" in saved.read_text(encoding="utf-8")
