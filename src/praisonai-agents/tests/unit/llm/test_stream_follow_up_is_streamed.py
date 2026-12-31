"""The reply after a tool call is streamed, with the schema of the turn."""
import json
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from praisonaiagents.llm.llm import LLM


class Out(BaseModel):
    answer: str


def lookup(n: int = 0) -> str:
    """Look something up."""
    return f"fact {n}"


def _chunk(content=None, call=None, finish=None):
    calls = None
    if call is not None:
        function = SimpleNamespace(name="lookup", arguments=json.dumps({"n": call}))
        calls = [SimpleNamespace(index=0, id=f"c{call}", type="function", function=function)]
    delta = SimpleNamespace(content=content, tool_calls=calls)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=finish)], usage=None)


def _run(monkeypatch, *replies, **kwargs):
    """Answer each request with the next reply; return the pieces, the requests and the tool runs."""
    replies, requests, ran = list(replies), [], []

    def completion(**params):
        requests.append(params)
        reply = replies.pop(0)
        return reply(params) if callable(reply) else iter(reply)

    def execute(name, arguments, tool_call_id=None):
        ran.append(arguments)
        return lookup(**arguments)

    monkeypatch.setattr("litellm.completion", completion)
    monkeypatch.setattr("praisonaiagents.llm.llm.check_model_request", lambda *a: None)
    llm = LLM(model="openai/gpt-4o-mini", api_key="test", max_retries=0)
    pieces, error = [], None
    try:
        for piece in llm.get_response_stream("go", tools=[lookup], execute_tool_fn=execute, **kwargs):
            pieces.append(piece)
    except Exception as exc:  # noqa: BLE001 - returned to the test
        error = exc
    return pieces, requests, ran, error


CALL_1, CALL_2 = [_chunk(call=1)], [_chunk("Let me check. "), _chunk(call=2)]
ANSWER = [_chunk("It "), _chunk("is "), _chunk("done.", finish="stop")]


def test_every_round_is_streamed_with_the_schema(monkeypatch):
    pieces, requests, ran, error = _run(monkeypatch, CALL_1, CALL_2, ANSWER, output_pydantic=Out)
    assert error is None
    assert pieces == ["It is done."]  # a typed answer is the last reply alone
    assert ran == [{"n": 1}, {"n": 2}]
    assert [r["stream"] for r in requests] == [True, True, True]
    assert all(r["response_format"]["json_schema"]["name"] == "Out" for r in requests)
    assert [m["role"] for m in requests[2]["messages"][-4:]] == ["assistant", "tool", "assistant", "tool"]
    assert requests[2]["messages"][-2]["content"] == "Let me check. "


def _unreadable(*before):
    def reply(params):
        assert params["stream"]
        yield from before
        raise ValueError("Expecting property name enclosed in double quotes")
    return reply


def _whole(params):
    assert not params["stream"]
    message = SimpleNamespace(content="whole answer", tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None)


def test_an_unreadable_follow_up_is_asked_for_once_more(monkeypatch):
    pieces, requests, ran, error = _run(monkeypatch, CALL_1, _unreadable(), _whole)
    assert error is None
    assert pieces == ["whole answer"]
    assert ran == [{"n": 1}]


def test_a_truncated_plain_follow_up_continues_after_the_already_run_tool(monkeypatch):
    def truncated(params):
        assert not params["stream"]
        message = SimpleNamespace(content="first ", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="length")], usage=None)

    pieces, requests, ran, error = _run(
        monkeypatch, CALL_1, _unreadable(), truncated, [_chunk("second", finish="stop")]
    )
    assert error is None
    assert pieces == ["first ", "second"]
    assert [request["stream"] for request in requests] == [True, True, False, True]
    assert ran == [{"n": 1}]


@pytest.mark.parametrize("reply", [
    _unreadable(_chunk("It ")),                                                  # text was already sent
    lambda params: (_ for _ in ()).throw(ConnectionError("connection reset")),   # not a reading problem
])
def test_a_broken_follow_up_does_not_start_again(monkeypatch, reply):
    pieces, requests, ran, error = _run(monkeypatch, CALL_1, reply)
    assert error is not None
    assert len(requests) == 2
    assert ran == [{"n": 1}]


def test_a_call_written_as_text_is_not_shown(monkeypatch):
    """Text that may start a call waits; text that turns out to be none is sent."""
    written = [_chunk("Next. <too"), _chunk('l_call>{"name": "lookup", "arguments": {"n": 2}}</tool'),
               _chunk("_call> Wait."), _chunk(finish="stop")]
    answer = [_chunk("a <b"), _chunk(">bold</b> word"), _chunk(finish="stop")]
    pieces, requests, ran, error = _run(monkeypatch, CALL_1, written, answer)
    assert error is None and ran == [{"n": 1}, {"n": 2}]
    assert pieces == ["Next. ", " Wait.", "a <b", ">bold</b> word"]


@pytest.mark.parametrize("status, plain", [(400, True), (422, True), (401, False)])
def test_a_server_that_streams_the_call_but_not_the_answer(monkeypatch, status, plain):
    """It is asked once without streaming, also when it does not say why it refused."""
    def refused(params):
        assert params["stream"]
        error = RuntimeError("refused")
        error.status_code = status
        raise error

    message = SimpleNamespace(content="the answer", tool_calls=None)
    answer = SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None)
    pieces, requests, ran, error = _run(monkeypatch, CALL_1, refused, lambda params: answer)
    assert ran == [{"n": 1}]
    assert [r["stream"] for r in requests] == ([True, True, False] if plain else [True, True])
    assert pieces == (["the answer"] if plain else [])
    assert (error is None) is plain


@pytest.mark.parametrize("before, after", [("İ ", " Wait."), (" Next. ", " Wait."), ("", "Wait.")])
def test_the_text_around_a_written_call_is_kept(monkeypatch, before, after):
    call = '<tool_call>{"name": "lookup", "arguments": {"n": 2}}</tool_call>'
    written = [_chunk(before), _chunk(call + " Wait.", finish="stop")]
    pieces, _, ran, error = _run(monkeypatch, CALL_1, written, ANSWER)
    assert error is None and ran == [{"n": 1}, {"n": 2}]
    assert pieces == [*filter(None, [before]), after, "It ", "is ", "done."]


@pytest.mark.parametrize("text, at", [
    ("Go. <tool_call>{", 4), ("İ <TOOL_", 2), ("Go. Action : lookup", 4), ("Go. A", 4), ("Go. action ", 4),
    ("fraction: 3", 11), ("a < b", 5), ("take action now", 15),
])
def test_where_a_written_call_may_start(text, at):
    from praisonaiagents.llm.adapters import _possible_call_at
    assert _possible_call_at(text) == at


def test_a_refused_request_without_streaming_is_final(monkeypatch):
    """A server that names the stream is asked without it at once; that answer is not asked for again."""
    def refused(params):
        error = RuntimeError("streaming is not supported" if params["stream"] else "refused")
        error.status_code = 400
        raise error

    _, requests, ran, error = _run(monkeypatch, CALL_1, refused, refused, refused)
    assert error is not None and ran == [{"n": 1}]
    assert [r["stream"] for r in requests] == [True, True, False]


@pytest.mark.parametrize("before", [[], [CALL_1]], ids=["first reply", "follow-up"])
def test_a_written_call_in_a_cut_reply_runs_instead_of_a_continuation(monkeypatch, before):
    written = [_chunk('<tool_call>{"name": "lookup", "arguments": {"n": 2}}</tool_call>'), _chunk(finish="length")]
    _, requests, ran, error = _run(monkeypatch, *before, written, ANSWER)
    assert error is None and ran == [{"n": 1}] * len(before) + [{"n": 2}]
    assert requests[-1]["messages"][-1]["role"] == "tool"


def test_a_written_call_can_finish_in_a_continuation(monkeypatch):
    partial = [_chunk('Next. <tool_call>{"name":"lookup","arguments":{"n":', finish="length")]

    def complete(params):
        assert params["messages"][-1]["role"] == "user"
        return iter([_chunk("2}}</tool_call>", finish="length")])

    def answer_or_wrong_call(params):
        if params["messages"][-1]["role"] == "user":
            return iter([_chunk(call=3, finish="tool_calls")])
        return iter(ANSWER)

    with pytest.warns(UserWarning, match="Answer cut off"):
        pieces, requests, ran, error = _run(
            monkeypatch, CALL_1, partial, complete, answer_or_wrong_call, ANSWER,
        )

    assert error is None
    assert ran == [{"n": 1}, {"n": 2}]
    assert pieces == ["Next. ", "It ", "is ", "done."]
    assert len(requests) == 4


def test_a_truncated_streamed_follow_up_continues_as_prose(monkeypatch):
    first = [_chunk("first ", finish="length")]
    second = [_chunk("second", finish="stop")]
    with pytest.warns(UserWarning, match="Answer cut off"):
        pieces, requests, ran, error = _run(monkeypatch, CALL_1, first, second)

    assert error is None
    assert ran == [{"n": 1}]
    assert pieces == ["first ", "second"]
    assert len(requests) == 3


def test_a_typed_stream_does_not_yield_the_draft_beside_a_tool_call(monkeypatch):
    """Seen with gpt-6-luna: the reply that calls the tool holds a first guess at the JSON."""
    draft = [_chunk('{"answer":"?"}'), _chunk(call=1)]
    final = [_chunk('{"answer":'), _chunk('"17"}', finish="stop")]
    pieces, _, ran, error = _run(monkeypatch, draft, draft, final, output_pydantic=Out)
    assert error is None and len(ran) == 2
    assert "".join(pieces) == '{"answer":"17"}'
