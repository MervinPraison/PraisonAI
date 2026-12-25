"""The trace, status and editor displays mark a failed tool as failed."""
import io

import pytest

from praisonaiagents import main
from praisonaiagents.llm._helpers import notify_tool_call
from praisonaiagents.output import editor, status, trace
from praisonaiagents.tools.trust import wrap_if_external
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


def test_the_status_display_shows_the_error_and_not_the_output_of_a_failed_tool(show):
    text = show(status, '{"stdout": "private rows", "error": "exit code 1"}', False)
    assert "exit code 1" in text and "private rows" not in text


@pytest.mark.parametrize("result,shown", [
    ({"error": "exit code 1", "stdout": "private rows " * 30}, "exit code 1"),
    ({"stdout": "private rows " * 30, "error": "exit code 1"}, "failed"),
    ({"rows": [{"error": "private rows"}], "log": "x" * 200, "error": "exit code 1"}, "failed"),
    ({"stdout": "private rows", "handle": object(), "error": "exit code 1"}, "failed"),
    ({"error": "card declined " * 30}, "✗ card declined"),
], ids=["error_first", "output_first", "nested", "not_json", "long_error"])
def test_a_cut_off_result_does_not_show_hidden_output(monkeypatch, result, shown):
    """The event carries 200 characters of the result, which often are no valid JSON."""
    monkeypatch.setattr(main, "sync_display_callbacks", {})
    out = io.StringIO()
    status.enable_status_output(file=out, use_color=False, show_tool_output=False)
    try:
        notify_tool_call("pay", {"to": "bob"}, result)
    finally:
        status.disable_status_output()
    assert shown in out.getvalue() and "private" not in out.getvalue()


@pytest.mark.parametrize("result,shown", [
    ({"stdout": "private rows", "error": "exit code 1"}, "✗ exit code 1"),
    ({"stdout": "private rows " * 30, "error": "exit code 1"}, "✗ failed"),
    ({"error": "exit code 1", "stdout": "private rows " * 30}, "✗ exit code 1"),
    ({"error": "HTTP 500"}, "✗ HTTP 500"),
    ({"error": 'say "no" ' * 40}, '✗ say "no" say'),
], ids=["short", "output_first", "error_first", "error_only", "long_error"])
def test_a_failed_external_tool_does_not_show_hidden_output(monkeypatch, result, shown):
    """All fields of its result are inside the marked error text."""
    monkeypatch.setattr(main, "sync_display_callbacks", {})
    out = io.StringIO()
    status.enable_status_output(file=out, use_color=False, show_tool_output=False)
    try:
        notify_tool_call("web_search", {"query": "q"}, wrap_if_external("web_search", result))
    finally:
        status.disable_status_output()
    assert shown in out.getvalue() and "private" not in out.getvalue()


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
