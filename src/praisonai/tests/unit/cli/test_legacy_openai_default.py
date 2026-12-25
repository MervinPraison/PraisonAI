"""Model selection for the legacy CLI commands and the interactive mode."""

from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import praisonaiagents
from praisonai.cli.legacy import interactive_legacy, subcommand_handlers
from praisonaiagents.llm.model_providers import DEFAULT_MODEL

MODEL_ENV = ("MODEL_NAME", "OPENAI_MODEL_NAME", "OPENAI_BASE_URL", "OPENAI_API_BASE")


@pytest.fixture(autouse=True)
def _clean_model_env(monkeypatch):
    for name in MODEL_ENV:
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize(
    ("env", "flag", "expected"),
    [
        ({}, None, DEFAULT_MODEL),
        ({"OPENAI_BASE_URL": "https://api.openai.com/v1/"}, None, DEFAULT_MODEL),
        ({"OPENAI_BASE_URL": "https://proxy.example/v1"}, None, DEFAULT_MODEL),
        ({"OPENAI_API_BASE": "https://proxy.example/v1"}, None, DEFAULT_MODEL),
        ({"OPENAI_MODEL_NAME": "chosen-openai"}, None, "chosen-openai"),
        ({"MODEL_NAME": "chosen-model", "OPENAI_MODEL_NAME": "other"}, None, "chosen-model"),
        ({"MODEL_NAME": "chosen-model"}, "chosen-flag", "chosen-flag"),
    ],
)
def test_commit_suggestion_preserves_model_precedence(monkeypatch, env, flag, expected):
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
    "base_url",
    [None, "https://proxy.example/v1"],
)
def test_context_command_uses_same_fallback(monkeypatch, base_url):
    if base_url:
        monkeypatch.setenv("OPENAI_BASE_URL", base_url)
    agent = Mock()
    monkeypatch.setitem(praisonaiagents.__dict__, "ContextAgent", agent)

    subcommand_handlers.handle_context_command(None, "https://example.com/repo", "summarize")

    agent.assert_called_once_with(llm=DEFAULT_MODEL, auto_analyze=False)
    agent.return_value.start.assert_called_once_with("https://example.com/repo summarize")


@pytest.mark.parametrize(
    ("env", "model", "expected"),
    [
        ({}, None, DEFAULT_MODEL),
        ({"MODEL_NAME": "chosen-model"}, None, "chosen-model"),
        ({"MODEL_NAME": "chosen-model"}, "chosen-flag", "chosen-flag"),
    ],
)
def test_research_gathering_agent_uses_the_requested_model(monkeypatch, env, model, expected):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    agent = Mock()
    researcher = Mock()
    researcher.DEFAULT_OPENAI_MODEL = "research-default"
    researcher.return_value.research.return_value = SimpleNamespace(report="done", citations=[])
    for name, value in {
        "Agent": agent, "Task": Mock(), "AgentTeam": Mock(), "DeepResearchAgent": researcher,
    }.items():
        monkeypatch.setitem(praisonaiagents.__dict__, name, value)
    import praisonai_code.tool_resolver as tool_resolver
    monkeypatch.setattr(tool_resolver, "resolve_tool", lambda _name: (lambda query: query))

    subcommand_handlers.handle_research_command(None, "topic", model=model, tools_path="search")

    assert agent.call_args.kwargs["llm"] == expected
    researcher.assert_called_once_with(model=model or "research-default")


@pytest.mark.parametrize(
    ("env", "session_model", "flag", "expected"),
    [
        ({}, None, None, DEFAULT_MODEL),
        ({"OPENAI_MODEL_NAME": "chosen-openai"}, None, None, "chosen-openai"),
        ({"OPENAI_MODEL_NAME": "chosen-openai"}, "session-model", None, "session-model"),
        ({}, "session-model", "chosen-flag", "chosen-flag"),
    ],
)
def test_interactive_mode_model_precedence(monkeypatch, env, session_model, flag, expected):
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    model = interactive_legacy._initial_model(
        SimpleNamespace(llm=flag), SimpleNamespace(current_model=session_model),
    )

    assert model == expected


@pytest.mark.parametrize(
    ("state", "expected"),
    [({}, DEFAULT_MODEL), ({"current_model": "session-model"}, "session-model")],
)
def test_interactive_context_command_model(monkeypatch, state, expected):
    # The alias shim can leave a stale package attribute, so take the live module.
    context_manager = import_module("praisonai.cli.features.context_manager")
    handler = Mock()
    monkeypatch.setattr(context_manager, "ContextManagerHandler", handler)
    monkeypatch.setattr(context_manager, "handle_context_command", Mock())

    interactive_legacy._handle_context_command(None, Mock(), "", state)

    assert handler.call_args.kwargs["model"] == expected
