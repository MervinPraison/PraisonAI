"""Tests: explicit --tools are deduplicated against default interactive tools."""

from types import SimpleNamespace
from unittest.mock import patch

from praisonaiagents.config.agent_init import _deduplicate_python_tools
from praisonai_code.cli.commands import run as run_cmd


def _make_edit_file(tag: str):
    def edit_file(path: str, content: str) -> str:
        return f"{tag}:{path}:{content}"

    return edit_file


def _make_read_file(tag: str):
    def read_file(path: str) -> str:
        return f"{tag}:{path}"

    return read_file


def test_merge_tools_by_name_dedupes_explicit_against_default():
    default_read = _make_read_file("default")
    default_edit = _make_edit_file("default")
    explicit_edit = _make_edit_file("explicit")

    merged = run_cmd._merge_tools_by_name(
        [default_read, default_edit],
        [explicit_edit],
        prefer_incoming=True,
    )

    assert len(merged) == 2
    assert merged[0] is default_read
    assert merged[1] is explicit_edit
    # Must pass core SDK duplicate-name validation cleanly.
    validated = _deduplicate_python_tools(merged, "TestAgent")
    assert len(validated) == 2


def test_wire_run_agent_config_deduplicates_explicit_tools_against_existing(monkeypatch):
    default_read = _make_read_file("default")
    default_edit = _make_edit_file("default")
    explicit_edit = _make_edit_file("explicit")
    toolset_edit = _make_edit_file("toolset")
    project_edit = _make_edit_file("project")

    monkeypatch.setattr(run_cmd, "_resolve_tools_arg", lambda *a, **k: [explicit_edit])
    monkeypatch.setattr(
        run_cmd, "_auto_discover_project_tools", lambda *a, **k: [project_edit]
    )
    monkeypatch.setattr(
        "praisonai_code.tool_resolver.resolve_toolsets",
        lambda names: [toolset_edit],
    )

    agent_config = {"name": "RunAgent", "tools": [default_read, default_edit]}
    run_cmd._wire_run_agent_config(
        agent_config,
        model="gpt-4o-mini",
        max_tokens=None,
        tools="edit_file",
        toolset="files",
        mcp=None,
        mcp_env=None,
        mcp_servers=None,
        memory=False,
        approval=None,
        approve_all_tools=False,
        approval_timeout=None,
        permissions_config=None,
        session_id=None,
        auto_save_name=None,
        no_rules=True,
        instructions=None,
        verbose=False,
    )

    tools = agent_config["tools"]
    assert len(tools) == 2
    assert tools[0] is default_read
    # Explicit --tools wins over default, toolset, and project tools.
    assert tools[1] is explicit_edit
    validated = _deduplicate_python_tools(tools, "RunAgent")
    assert len(validated) == 2


def test_direct_prompt_deduplicates_explicit_tools_against_default_interactive_tools():
    from praisonai.cli.legacy import direct_prompt

    default_read = _make_read_file("default")
    default_edit = _make_edit_file("default")
    explicit_edit = _make_edit_file("explicit")
    toolset_edit = _make_edit_file("toolset")
    project_edit = _make_edit_file("project")

    captured = {}

    class _FakeAgent:
        def __init__(self, **kwargs):
            # Exercise the real SDK duplicate check to prove DuplicateToolNameError is not raised.
            tools = kwargs.get("tools") or []
            _deduplicate_python_tools(tools, kwargs.get("name", "DirectAgent"))
            captured["tools"] = list(tools)

        def start(self, prompt):
            return "ok"

        def chat(self, prompt):
            return "ok"

    cli_stub = SimpleNamespace(
        args=SimpleNamespace(
            no_rules=True,
            no_tools=False,
            tools="edit_file",
            toolset="files",
            llm=None,
            verbose=0,
            autonomy=None,
            acp=False,
            lsp=False,
            planning=False,
            memory=False,
            auto_save=None,
            history=None,
            resume_session=None,
            claude_memory=False,
            message_steering=False,
            rpm=None,
            tpm=None,
            prompt_caching=False,
            tool_timeout=60,
            tool_retry_attempts=1,
            tool_retry_delay=1000,
            tool_retry_backoff=2.0,
            tool_retry_on="timeout",
            approval=None,
            mcp=None,
            stream=False,
            save=None,
            output=None,
        ),
        _load_interactive_tools=lambda: [default_read, default_edit],
        _load_tools=lambda spec: [explicit_edit],
        _load_toolsets=lambda names: [toolset_edit],
        _rewrite_query_if_enabled=lambda p: p,
        _expand_prompt_if_enabled=lambda p: p,
        _save_output=lambda *a, **k: None,
        _resolve_display_mode=lambda: "silent",
        _execute_agent_minimal_output=lambda agent, prompt, **kw: agent.start(prompt),
    )

    with (
        patch.object(direct_prompt, "_availability_flag", return_value=True),
        patch("praisonaiagents.Agent", _FakeAgent),
        patch(
            "praisonai_code.cli.features.custom_definitions.discover_project_tools",
            return_value=[project_edit],
        ),
    ):
        result = direct_prompt.handle_direct_prompt(cli_stub, "Edit the file")

    assert result == "ok"
    assert captured["tools"] == [default_read, explicit_edit]
