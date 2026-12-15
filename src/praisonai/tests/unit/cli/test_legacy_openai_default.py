"""Model selection for legacy CLI commit and context commands."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import praisonaiagents
from praisonai.cli.legacy import subcommand_handlers


@pytest.mark.parametrize(
    ("env", "flag", "expected"),
    [
        ({}, None, "gpt-6-luna"),
        ({"OPENAI_BASE_URL": "https://api.openai.com/v1/"}, None, "gpt-6-luna"),
        ({"OPENAI_BASE_URL": "https://proxy.example/v1"}, None, "gpt-4o-mini"),
        ({"OPENAI_API_BASE": "https://proxy.example/v1"}, None, "gpt-4o-mini"),
        ({"OPENAI_MODEL_NAME": "chosen-openai"}, None, "chosen-openai"),
        ({"MODEL_NAME": "chosen-model", "OPENAI_MODEL_NAME": "other"}, None, "chosen-model"),
        ({"MODEL_NAME": "chosen-model"}, "chosen-flag", "chosen-flag"),
    ],
)
def test_commit_suggestion_preserves_model_precedence(monkeypatch, env, flag, expected):
    for name in ("MODEL_NAME", "OPENAI_MODEL_NAME", "OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    agent = Mock()
    agent.return_value.chat.return_value = "fix: update documentation"
    monkeypatch.setitem(praisonaiagents.__dict__, "Agent", agent)
    git = Mock(return_value=SimpleNamespace(stdout="README.md | 1 +"))
    monkeypatch.setattr(subcommand_handlers.subprocess, "run", git)
    monkeypatch.setattr("builtins.input", lambda _: "n")

    context = SimpleNamespace(
        args=SimpleNamespace(llm=flag),
        _check_sensitive_content=Mock(return_value=[]),
    )
    subcommand_handlers.handle_commit_command(context, [])

    assert agent.call_args.kwargs["llm"] == expected
    agent.return_value.chat.assert_called_once()
    assert all(call.args[0][1] in {"rev-parse", "diff"} for call in git.call_args_list)



@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        (None, "gpt-6-luna"),
        ("https://proxy.example/v1", "gpt-4o-mini"),
    ],
)
def test_context_command_uses_same_fallback(monkeypatch, base_url, expected):
    for name in ("MODEL_NAME", "OPENAI_MODEL_NAME", "OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.delenv(name, raising=False)
    if base_url:
        monkeypatch.setenv("OPENAI_BASE_URL", base_url)
    agent = Mock()
    monkeypatch.setitem(praisonaiagents.__dict__, "ContextAgent", agent)

    subcommand_handlers.handle_context_command(None, "https://example.com/repo", "summarize")

    agent.assert_called_once_with(llm=expected, auto_analyze=False)
    agent.return_value.start.assert_called_once_with("https://example.com/repo summarize")
