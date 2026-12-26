"""The note and the late result of an external tool that defers are marked like its other results."""
import json

import pytest

from praisonaiagents.tools.call_executor import defer, get_deferred_resolver
from praisonaiagents.tools.trust import EXTERNAL_CONTENT_FENCE_CLOSE, EXTERNAL_CONTENT_FENCE_OPEN, wrap_if_external
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    MODES, ROUTES, _agent, _tool_outputs, _turn, stub,
)

NOTE = "queued; the third-party service says it will take about ten minutes"
LATE = "the text that the third-party service sent when the job was done"


def _fenced(text):
    return f"{EXTERNAL_CONTENT_FENCE_OPEN}\n{text}\n{EXTERNAL_CONTENT_FENCE_CLOSE}"


def _tool(name, handle, ready=False):
    def tool(query: str):
        """Look something up."""
        if ready:
            get_deferred_resolver().resolve(handle, LATE)
        return defer(note=NOTE, handle_id=handle)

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
    if (route, mode) != ("openai_client", "achat"):  # keeps only a result that comes during the turn
        assert agent.chat_history[-1]["content"] == f"[deferred:{name}] {mark(LATE)}"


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
    assert agent.chat_history[-1]["content"] == f"[deferred:web_search] {_fenced(value)}"


def test_wrap_keeps_the_handle():
    deferred = defer(note=NOTE, handle_id="h")
    wrapped = wrap_if_external("web_search", deferred)
    assert (wrapped.handle_id, wrapped.note, deferred.note) == ("h", _fenced(NOTE), NOTE)
    assert wrap_if_external("local_lookup", deferred) is deferred
