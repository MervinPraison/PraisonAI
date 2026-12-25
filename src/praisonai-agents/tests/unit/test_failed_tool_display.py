"""The trace, status and editor displays mark a failed tool as failed."""
import io

import pytest

from praisonaiagents import main
from praisonaiagents.output import editor, status, trace
from tests.unit.contract.test_chat_path_contract import MODES, ROUTES, _agent, _turn, stub  # noqa: F401  (fixture)


@pytest.fixture
def show(monkeypatch, capsys):
    """Sends one ``tool_call`` event to a display and returns what it printed."""
    monkeypatch.setattr(main, "sync_display_callbacks", {})

    def run(module, output, success):
        out = io.StringIO()
        if module is trace:
            trace.enable_trace_output(file=out, use_color=False)
        elif module is status:
            status.enable_status_output(file=out, use_color=False)
        else:
            editor.enable_editor_output(use_color=False)
        try:
            main.execute_sync_callback("tool_call", message="m", tool_name="pay", tool_input={"to": "bob"},
                                       tool_output=output, success=success)
        finally:
            getattr(module, f"disable_{module.__name__.rsplit('.', 1)[-1]}_output")()
        return out.getvalue() + capsys.readouterr().out
    return run


@pytest.mark.parametrize("module,mark", [(trace, "✗"), (status, "✗"), (editor, "⚠")], ids=["trace", "status", "editor"])
@pytest.mark.parametrize("output", ['{"error": "card declined"}', '{"error": {"message": "card declined"}}',
                                    '{"error": "cut off after 200 charac', ""],
                         ids=["error", "object", "truncated", "empty"])
def test_a_failed_tool_is_marked_as_failed(show, module, mark, output):
    text = show(module, output, False)
    assert mark in text and "✓" not in text
    text = show(module, "42", True)
    assert mark not in text and "42" in text


@pytest.mark.parametrize("error,failed", [("", False), ("card declined", True)], ids=["empty", "error"])
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("mode", MODES)
def test_every_chat_path_reports_whether_the_tool_failed(stub, monkeypatch, mode, route, error, failed):  # noqa: F811
    """``download_file`` and others return ``"error": ""`` on success."""
    def fetch(query: str) -> dict:
        """Fetch a file."""
        return {"size": 3, "error": error}

    seen = []
    monkeypatch.setattr(main, "sync_display_callbacks",
                        {"tool_call": lambda success=None, **_: seen.append(success)})
    _turn(_agent(route, stub, tools=[fetch]), mode)
    assert seen == [not failed]
