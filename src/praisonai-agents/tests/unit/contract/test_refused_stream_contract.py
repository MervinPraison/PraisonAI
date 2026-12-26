"""A turn goes on without streaming when the server refuses to stream, and a failed one says why.

chat(stream=True) on the OpenAI client is not in STREAMING: it sends plain requests.
"""

import json

import pytest

from praisonaiagents.agent.interrupt import InterruptController
from praisonaiagents.hooks import after_model
from praisonaiagents.streaming.events import StreamEventType
from tests.unit.contract import test_chat_path_contract as paths
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    REQUESTS, STATE, _agent, _turn, stub,
)


STREAMING = [("openai_client", "achat"), ("litellm_chat", "chat"), ("litellm_chat", "achat"),
             ("litellm_responses", "chat"), ("litellm_responses", "achat")]


@pytest.fixture
def tool():
    def lookup(query: str) -> str:
        """Look something up."""
        lookup.ran += 1
        return "found it"

    lookup.ran = 0
    return lookup


@pytest.fixture
def answer(monkeypatch):
    """``answer(status, message, when)``: the server sends this error when ``when(is_stream, after_tool)``."""
    send = paths._Handler._send

    def set_up(status, message, when):
        def reply(self, code, body, ctype="application/json"):
            if when(ctype == "text/event-stream", "found it" in json.dumps(REQUESTS[-1][1])):
                code, body, ctype = status, json.dumps({"error": {"message": message}}), "application/json"
            return send(self, code, body, ctype)

        monkeypatch.setattr(paths._Handler, "_send", reply)

    return set_up


def _streamed():
    return [bool(req.get("stream")) for _, req in REQUESTS]


@pytest.mark.parametrize("verbose", [False, True], ids=["silent", "verbose"])
@pytest.mark.parametrize("refused", ["text", "tool", "after_tool"])
@pytest.mark.parametrize("route,mode", STREAMING)
def test_a_refused_stream_is_asked_again_without(stub, answer, tool, route, mode, refused, verbose):  # noqa: F811
    """The refused request is sent again, not the turn: a tool that ran does not run again."""
    answer(400, "Streaming unsupported", lambda stream, after: stream and (after or refused != "after_tool"))
    with_tool = refused != "text"
    agent, text = _agent(route, stub, tools=[tool] if with_tool else None,
                         output="verbose" if verbose else "silent"), []
    agent.stream_emitter.add_callback(lambda event: text.append(event.content or ""))
    assert _turn(agent, mode, stream=True) == "hello"
    assert _streamed() == {"text": [True, False], "tool": [True, False] * 2, "after_tool": [True, True, False]}[refused]
    assert not any("stream_options" in req for _, req in REQUESTS if not req.get("stream"))
    assert (tool.ran, agent.cost_summary["llm_calls"]) == (with_tool, 1 + with_tool)
    if route == "openai_client":  # LiteLLM's routes send an agent's listeners no events
        assert "".join(text) == "hello"


@pytest.mark.parametrize("middleware", [False, True], ids=["plain", "middleware"])
def test_iter_stream_goes_on_when_the_answer_to_a_tool_is_not_streamed(stub, answer, tool, middleware):  # noqa: F811
    """It raised the server's error, although the tools had run."""
    seen, events = [], []

    @after_model
    def watch(response):
        seen.append(response)
        return response

    answer(400, "Streaming unsupported", lambda stream, after: stream and after)
    STATE["tool_rounds"] = 2
    agent = _agent("openai_client", stub, tools=[tool], hooks=[watch] if middleware else None)
    agent.stream_emitter.add_callback(lambda event: events.append(event.type))
    assert "".join(agent.iter_stream("go")) == "hello"
    assert _streamed() == [True, True, False, True, False]
    assert (tool.ran, agent.cost_summary["llm_calls"]) == (2, 3)
    assert events.count(StreamEventType.FIRST_TOKEN) == 1
    assert [m["role"] for m in agent.chat_history] == ["user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert len(seen) == 3 * middleware


def test_a_stream_refused_with_501_after_a_tool_is_not_waited_for(stub, answer, tool, monkeypatch):  # noqa: F811
    """The agent waits and tries again after a server error, but a 501 does not go away."""
    answer(501, "Not implemented", lambda stream, after: stream and after)
    agent, waits = _agent("openai_client", stub, tools=[tool]), []

    async def wait(error, attempt, cancel_token):
        waits.append(error)
        return False

    monkeypatch.setattr(agent, "_wait_for_followup", wait)
    assert _turn(agent, "achat", stream=True) == "hello"
    assert (waits, tool.ran, _streamed()[-1]) == ([], 1, False)


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_litellm_does_not_wait_for_a_refused_stream(stub, answer, mode):  # noqa: F811
    answer(415, "Unsupported media type", lambda stream, after: stream)
    assert _turn(_agent("litellm_chat", stub), mode, stream=True) == "hello"
    assert _streamed() == [True, False]


@pytest.mark.parametrize("missing,sent", [
    ("every", [("/responses", True), ("/chat/completions", True), ("/chat/completions", False)]),
    ("plain", [("/responses", True), ("/responses", False), ("/chat/completions", True), ("/chat/completions", False)]),
])
@pytest.mark.parametrize("mode", ["chat", "achat", "iter_stream"])
def test_a_server_without_the_responses_api_may_refuse_to_stream_too(stub, monkeypatch, mode, missing, sent):  # noqa: F811
    """The missing route sends the turn to Chat Completions, and there the refused stream is asked again."""
    send = paths._Handler._send

    def reply(self, code, body, ctype="application/json"):
        stream = ctype == "text/event-stream"
        if REQUESTS[-1][0] == "/responses" and (missing == "every" or not stream):
            code, body, ctype = 404, json.dumps({"error": {"message": "Not found"}}), "application/json"
        elif stream:
            code, body, ctype = 415, json.dumps({"error": {"message": "Unsupported media type"}}), "application/json"
        return send(self, code, body, ctype)

    monkeypatch.setattr(paths._Handler, "_send", reply)
    agent = _agent("litellm_responses", stub)
    answer = "".join(agent.iter_stream("go")) if mode == "iter_stream" else _turn(agent, mode, stream=True)
    assert (answer, [(path, bool(req.get("stream"))) for path, req in REQUESTS]) == ("hello", sent)


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.parametrize("message", ["Unknown parameter: foo", "An upstream server failed"])
@pytest.mark.parametrize("route,mode", STREAMING[:3])
def test_a_request_that_is_wrong_in_itself_is_asked_once(stub, answer, route, mode, message):  # noqa: F811
    answer(400, message, lambda stream, after: True)
    assert _turn(_agent(route, stub), mode, stream=True) is None
    assert _streamed() == [True]


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_a_request_litellm_gives_up_on_is_reported_as_refused(stub, answer, mode, stream):  # noqa: F811
    """LiteLLM answers None after a 422, and the turn failed on that None: "'NoneType' object is not ..."."""
    answer(422, "Unknown parameter: foo", lambda stream, after: True)
    agent = _agent("litellm_chat", stub)
    with pytest.warns(FutureWarning):
        assert _turn(agent, mode, stream=stream) is None
    assert "refused the request with status 422" in str(agent._last_error)


@pytest.mark.parametrize("cancellable", [False, True])
@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_a_stream_litellm_gives_up_on_goes_on_without_streaming(stub, answer, mode, cancellable):  # noqa: F811
    answer(422, "Streaming unsupported", lambda stream, after: stream)
    token = {"cancel_token": InterruptController()} if cancellable else {}
    assert _turn(_agent("litellm_chat", stub), mode, stream=True, **token) == "hello"
    assert _streamed() == [True, True, False]  # LiteLLM repeats a 422 itself
