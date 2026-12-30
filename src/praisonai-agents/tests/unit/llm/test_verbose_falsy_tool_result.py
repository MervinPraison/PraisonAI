"""Verbose tool-call display for a tool that returns 0, False or an empty string."""
import asyncio
import json

import pytest

pytest.importorskip("litellm")


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.chdir(tmp_path)


def _resp(message):
    import litellm
    return litellm.ModelResponse(
        choices=[{"message": message, "finish_reason": "stop", "index": 0}],
        usage={"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6})


def _install(monkeypatch):
    import litellm

    def respond(kwargs):
        if any(m.get("role") == "tool" for m in kwargs["messages"]):
            return _resp({"role": "assistant", "content": "done"})
        return _resp({"role": "assistant", "content": "", "tool_calls": [{
            "id": "c1", "type": "function",
            "function": {"name": "count_items", "arguments": json.dumps({})}}]})

    async def arespond(*a, **k):
        return respond(k)

    monkeypatch.setattr(litellm, "completion", lambda *a, **k: respond(k))
    monkeypatch.setattr(litellm, "acompletion", arespond)


def _capture_display(monkeypatch):
    from praisonaiagents.llm import llm as llm_module
    shown = []
    real = dict(llm_module._get_display_functions())
    real["display_tool_call"] = lambda message, **kwargs: shown.append(message)
    monkeypatch.setattr(llm_module, "_get_display_functions", lambda: real)
    return shown


def count_items() -> int:
    "Count the items."
    return 0


def _run(monkeypatch, mode, value):
    from praisonaiagents.llm.llm import LLM
    _install(monkeypatch)
    shown = _capture_display(monkeypatch)
    llm = LLM(model="anthropic/claude-3-haiku-20240307")
    kwargs = {
        "prompt": "how many items?",
        "tools": [count_items],
        "execute_tool_fn": lambda name, args, *a, **k: value,
        "stream": False,
        "verbose": True,
    }
    if mode == "sync":
        result = llm.get_response(**kwargs)
    else:
        result = asyncio.run(llm.get_response_async(**kwargs))
    tool_lines = [m for m in shown if "count_items" in m]
    assert tool_lines, shown
    return result, tool_lines[0]


@pytest.mark.parametrize("value", [0, False, ""])
@pytest.mark.parametrize("mode", ["sync", "async"])
def test_falsy_result_is_shown_not_reported_as_no_output(monkeypatch, mode, value):
    result, line = _run(monkeypatch, mode, value)
    assert result == "done"
    assert f"Function returned: {value}" in line
    assert "Function returned no output" not in line


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_none_result_still_reported_as_no_output(monkeypatch, mode):
    _, line = _run(monkeypatch, mode, None)
    assert "Function returned no output" in line
