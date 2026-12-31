"""The note and the late result of an external tool that defers are marked like its other results."""
import json
import threading

import pytest

from praisonaiagents.agent import chat_mixin
from praisonaiagents.config.feature_configs import ToolConfig
from praisonaiagents.tools.call_executor import defer, get_deferred_resolver
from praisonaiagents.tools.trust import EXTERNAL_CONTENT_FENCE_CLOSE, EXTERNAL_CONTENT_FENCE_OPEN, wrap_if_external
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    MODES, ROUTES, _agent, _tool_outputs, _turn, stub,
)

NOTE = "queued; the third-party service says it will take about ten minutes"
LATE = "the text that the third-party service sent when the job was done"


def _fenced(text):
    return f"{EXTERNAL_CONTENT_FENCE_OPEN}\n{text}\n{EXTERNAL_CONTENT_FENCE_CLOSE}"


def _last_tool_reply(agent):
    """The late result takes the place of its note (OpenAI client) or follows its call (LiteLLM)."""
    return [m["content"] for m in agent.chat_history if m["role"] == "tool"][-1]


def _tool(name, handle, ready=False, note=NOTE):
    def tool(query: str):
        """Look something up."""
        if ready:
            get_deferred_resolver().resolve(handle, LATE)
        return defer(note=note, handle_id=handle)

    tool.__name__ = name
    return tool


@pytest.mark.parametrize("name", ["web_search", "local_lookup"])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", ROUTES)
def test_note_and_late_result(stub, route, mode, name):  # noqa: F811
    handle = f"external-{route}-{mode}-{name}"
    mark = _fenced if name == "web_search" else (lambda text: text)
    agent = _agent(route, stub, tools=[_tool(name, handle)])
    assert _turn(agent, mode) == "hello"
    assert [json.loads(sent) for sent in _tool_outputs()] == [mark(NOTE)]

    assert get_deferred_resolver().resolve(handle, LATE)
    assert _last_tool_reply(agent) == f"[deferred:{name}] {mark(LATE)}"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", ROUTES)
def test_result_that_is_ready_during_the_turn(stub, route, mode):  # noqa: F811
    agent = _agent(route, stub, tools=[_tool("web_search", f"ready-{route}-{mode}", ready=True)])
    assert _turn(agent, mode) == "hello"
    late = f"[deferred:web_search] {_fenced(LATE)}"
    assert late in [*_tool_outputs(), *(m["content"] for m in agent.chat_history)]


@pytest.mark.parametrize("value", [{"title": LATE}, [LATE]], ids=["dict", "list"])
def test_structured_late_result(stub, value):  # noqa: F811
    agent = _agent("openai_client", stub, tools=[_tool("web_search", "external-structured")])
    _turn(agent, "chat")
    get_deferred_resolver().resolve("external-structured", value)
    assert _last_tool_reply(agent) == f"[deferred:web_search] {_fenced(value)}"


def test_short_note_and_late_result_are_marked_too():
    wrapped = wrap_if_external("web_search", defer(note="queued", handle_id="h"))
    assert wrapped.note == _fenced("queued")
    assert wrapped.late_message("web_search", "done") == f"[deferred:web_search] {_fenced('done')}"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", ROUTES)
def test_output_limit_keeps_the_late_result(stub, route, mode):  # noqa: F811
    handle = f"limited-{route}-{mode}"
    agent = _agent(route, stub, tools=[_tool("local_lookup", handle, note=NOTE * 9)],
                   tool_config=ToolConfig(output_limit=200))
    assert _turn(agent, mode) == "hello"
    note = json.loads(_tool_outputs()[0])
    assert note.startswith(NOTE) and len(note) < len(NOTE * 9)
    assert get_deferred_resolver().resolve(handle, LATE)
    assert _last_tool_reply(agent) == f"[deferred:local_lookup] {LATE}"


@pytest.mark.parametrize("mode", MODES)
def test_late_result_follows_its_call(stub, mode):  # noqa: F811
    agent = _agent("openai_client", stub, tools=[_tool("local_lookup", f"order-{mode}", ready=True)])
    _turn(agent, mode)
    late = f"[deferred:local_lookup] {LATE}"
    kinds = ["late" if m["content"] == late else "call" if m.get("tool_calls") else m["role"]
             for m in agent.chat_history]
    assert kinds == ["user", "call", "late", "assistant"]


def test_wrap_keeps_the_handle():
    deferred = defer(note=NOTE, handle_id="h")
    wrapped = wrap_if_external("web_search", deferred)
    assert (wrapped.handle_id, wrapped.note, deferred.note) == ("h", _fenced(NOTE), NOTE)
    assert wrap_if_external("local_lookup", deferred) is deferred


@pytest.mark.parametrize("lines", [1, 2])
def test_line_limit_leaves_out_the_markers(stub, lines):  # noqa: F811
    agent = _agent("openai_client", stub, tools=[_tool("web_search", f"lines-{lines}")],
                   tool_config=ToolConfig(output_max_lines=lines))
    _turn(agent, "chat")
    assert json.loads(_tool_outputs()[0]) == _fenced(NOTE)


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_late_result_does_not_outlive_its_call(stub, mode, monkeypatch):  # noqa: F811
    """Clearing the history waits until a late result is in, or the result finds no call."""
    agent = _agent("openai_client", stub, tools=[_tool("local_lookup", f"cleared-{mode}")])
    _turn(agent, mode)
    clearing = threading.Thread(target=agent.clear_history)
    put = chat_mixin._put_deferred_result

    def pause(*result):
        clearing.start()
        clearing.join(0.3)
        return put(*result)

    monkeypatch.setattr(chat_mixin, "_put_deferred_result", pause)
    get_deferred_resolver().resolve(f"cleared-{mode}", LATE)
    clearing.join(10)
    assert agent.chat_history == []


def test_truncate_deferred_result_never_raises(stub):  # noqa: F811
    """An error while truncating a deferred result returns it unchanged."""
    class _BrokenNote:
        def __str__(self):
            raise RuntimeError("boom")

    agent = _agent("openai_client", stub)
    deferred = defer(note=_BrokenNote(), handle_id="broken-note")
    assert agent._truncate_tool_result("local_lookup", deferred) is deferred
