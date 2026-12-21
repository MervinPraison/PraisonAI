"""Literal text in the console approval dialog."""

from io import StringIO
from unittest.mock import Mock

from rich.console import Console

from praisonaiagents.approval import backends
from praisonaiagents.approval.backends import ConsoleBackend
from praisonaiagents.approval.protocols import ApprovalRequest


def test_approval_dialog_shows_literal_text_and_menu_keys(monkeypatch):
    output = StringIO()
    console = Console(file=output, width=200, no_color=True)
    prompt = Mock()
    prompt.ask.return_value = "a"
    scope = "/srv/[root]/:lock:"
    monkeypatch.setattr(backends, "_get_rich_console", lambda: lambda: console)
    monkeypatch.setattr(backends, "_get_rich_prompt", lambda: prompt)
    monkeypatch.setattr(backends, "_suggest_scope_pattern", lambda request: scope)

    request = ApprovalRequest(
        tool_name="write[config]",
        arguments={"[path]": "C:\\[app]\\", ":memo:": "keep [/] literal"},
        risk_level="high",
        agent_name="[lead]:smile:",
    )
    decision = ConsoleBackend().request_approval_sync(request)
    rendered = output.getvalue()

    assert decision.approved is True
    assert decision.scope_pattern == scope
    assert "Function: write[config]" in rendered
    assert "Agent: [lead]:smile:" in rendered
    assert "[path]: C:\\[app]\\ " in rendered
    assert "[path]: C:\\[app]\\\\" not in rendered
    assert ":memo:: keep [/] literal" in rendered
    assert "Allow write[config]?" in rendered
    assert f"[a] always ({scope})" in rendered
    for choice in prompt.ask.call_args.kwargs["choices"]:
        assert f"[{choice}]" in rendered


def test_diff_context_renders_literal_text(monkeypatch):
    output = StringIO()
    console = Console(file=output, width=200, no_color=True)
    prompt = Mock()
    prompt.ask.return_value = "o"
    monkeypatch.setattr(backends, "_get_rich_console", lambda: lambda: console)
    monkeypatch.setattr(backends, "_get_rich_prompt", lambda: prompt)
    monkeypatch.setattr(backends, "_suggest_scope_pattern", lambda request: None)

    diff = "+++ b/[weird].py\n@@ -1 +1 @@\n-old[x]\n+new[/]keep\n"
    request = ApprovalRequest(
        tool_name="edit",
        arguments={},
        risk_level="low",
        context={"diff": diff},
    )
    decision = ConsoleBackend().request_approval_sync(request)
    rendered = output.getvalue()

    assert decision.approved is True
    assert "+++ b/[weird].py" in rendered
    assert "-old[x]" in rendered
    assert "+new[/]keep" in rendered
    assert "[bold]" not in rendered and "[dim]" not in rendered
