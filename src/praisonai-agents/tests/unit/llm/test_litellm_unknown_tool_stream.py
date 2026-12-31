"""VER-11: LiteLLM streaming must not send redundant requests on unknown/invalid tools.

Covers:
1. A streamed tool call for a tool that does not exist (or with unparseable args)
   followed by a provider 400/422 must NOT replay a redundant ``stream=False``
   request — try the stream once and surface the error.
2. Explicit stream-refusal errors (e.g. ``streaming is not supported``) still
   fall back once via ``_completion_with_retry``.
3. A model repeating the same unknown tool call on the streaming path stalls out
   after the first failed call and closes once with tools disabled, matching the
   non-streaming fallback loop.
4. Valid declared tools keep existing bare-400 fallback and multi-round behaviour.
5. Ollama (``max_tool_repairs=2``) vs non-Ollama (``max_tool_repairs=0``) single
   unknown-tool recovery request counts on ``get_response``.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from praisonaiagents import Agent
from praisonaiagents.llm.llm import LLM


@pytest.fixture(autouse=True)
def _isolate_home_and_cwd(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))


def lookup(query: str = "x") -> str:
    """Look something up."""
    return f"found:{query}"


def _chunk(content=None, tool_name=None, arguments="{}", call_id="c1", finish=None):
    calls = None
    if tool_name is not None:
        fn = SimpleNamespace(name=tool_name, arguments=arguments)
        calls = [SimpleNamespace(index=0, id=call_id, type="function", function=fn)]
    delta = SimpleNamespace(content=content, tool_calls=calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason=finish)],
        usage=None,
    )


def _multi_call_chunk(calls_spec, finish="tool_calls"):
    calls = [
        SimpleNamespace(
            index=idx,
            id=call_id,
            type="function",
            function=SimpleNamespace(name=name, arguments=args),
        )
        for idx, (name, args, call_id) in enumerate(calls_spec)
    ]
    delta = SimpleNamespace(content=None, tool_calls=calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason=finish)],
        usage=None,
    )


def _plain_dict(content=None, tool_name=None, arguments="{}", call_id="c1", finish="stop"):
    calls = None
    if tool_name is not None:
        calls = [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": tool_name, "arguments": arguments},
            }
        ]
    return {
        "choices": [
            {
                "message": {"content": content, "tool_calls": calls},
                "finish_reason": finish,
            }
        ]
    }


def _run_stream(monkeypatch, replies, *, model="openai/local-model", **kwargs):
    replies, requests, executed = list(replies), [], []

    def completion(**params):
        requests.append(params)
        reply = replies.pop(0)
        return reply(params) if callable(reply) else iter(reply)

    def execute(name, arguments, tool_call_id=None):
        executed.append((name, arguments))
        if name == "lookup":
            return lookup(**arguments)
        return {"error": f"Tool '{name}' not found. Available tools: ['lookup']"}

    monkeypatch.setattr("litellm.completion", completion)
    monkeypatch.setattr("praisonaiagents.llm.llm.check_model_request", lambda *a: None)
    llm = LLM(model=model, api_key="sk-test", max_retries=0)
    pieces, error = [], None
    try:
        for piece in llm.get_response_stream(
            "go", tools=[lookup], execute_tool_fn=execute, **kwargs
        ):
            pieces.append(piece)
    except Exception as exc:  # noqa: BLE001 - asserted by each test
        error = exc
    return pieces, requests, executed, error


@pytest.mark.parametrize("status", [400, 422])
def test_unknown_tool_followup_400_or_422_does_not_replay_non_streaming(monkeypatch, status):
    """Streamed unknown tool + provider 400/422 follow-up sends exactly 2 requests."""
    ghost_call = [_chunk(tool_name="ghost_tool", arguments='{"q": "x"}', finish="tool_calls")]

    def reject(params):
        err = RuntimeError("Invalid tool call: function 'ghost_tool' does not exist")
        err.status_code = status
        raise err

    pieces, requests, executed, error = _run_stream(monkeypatch, [ghost_call, reject, reject])

    assert error is not None
    assert "ghost_tool" in str(error)
    assert executed == [("ghost_tool", {"q": "x"})]
    assert [r["stream"] for r in requests] == [True, True]
    assert pieces == []


def test_unknown_tool_followup_explicit_stream_refusal_still_falls_back_once(monkeypatch):
    """If the server explicitly says streaming is unsupported, fall back once without streaming."""
    ghost_call = [_chunk(tool_name="ghost_tool", arguments='{"q": "x"}', finish="tool_calls")]

    def refuse_stream(params):
        if params["stream"]:
            err = RuntimeError("This model does not support streaming")
            err.status_code = 400
            raise err
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="That tool does not exist.", tool_calls=None),
                    finish_reason="stop",
                )
            ],
            usage=None,
        )

    pieces, requests, executed, error = _run_stream(
        monkeypatch, [ghost_call, refuse_stream, refuse_stream]
    )

    assert error is None
    assert executed == [("ghost_tool", {"q": "x"})]
    assert [r["stream"] for r in requests] == [True, True, False]
    assert "".join(pieces) == "That tool does not exist."


def test_unparseable_tool_arguments_followup_400_does_not_replay_non_streaming(monkeypatch):
    """A parse-error-only round followed by 400 does not send a third plain request."""
    broken_call = [_chunk(tool_name="lookup", arguments="{not json", finish="tool_calls")]

    def reject(params):
        err = RuntimeError("Invalid arguments in assistant message")
        err.status_code = 400
        raise err

    pieces, requests, executed, error = _run_stream(monkeypatch, [broken_call, reject, reject])

    assert error is not None
    assert getattr(error, "_praisonai_tools_ran", False) is True
    assert executed == []
    assert [r["stream"] for r in requests] == [True, True]
    assert pieces == []


def test_repeated_unknown_tool_stream_breaks_early_and_finalises(monkeypatch):
    """Repeating an identical unknown tool call stalls after 1 execution and closes once."""
    def reply(params):
        if not params.get("tools"):
            return _plain_dict(content="Sorry, that tool does not exist.")
        return iter(
            [
                _chunk(
                    tool_name="ghost_tool",
                    arguments='{"q": "x"}',
                    call_id=f"c{len(params['messages'])}",
                    finish="tool_calls",
                )
            ]
        )

    pieces, requests, executed, error = _run_stream(
        monkeypatch,
        [reply, reply, reply, reply, reply],
        max_tool_calls_per_turn=5,
        max_iterations=5,
    )

    assert error is None
    assert executed == [("ghost_tool", {"q": "x"})]
    assert len(requests) == 3
    assert [r["stream"] for r in requests] == [True, True, False]
    assert "tools" not in requests[-1]
    assert pieces == ["Sorry, that tool does not exist."]


def test_repeated_unknown_tool_stream_resets_after_steering(monkeypatch):
    """User steering between rounds resets the repeated-call fingerprint."""
    steering = [[], ["try again"]]

    def reply(params):
        tool_msgs = [m for m in params["messages"] if m.get("role") == "tool"]
        if len(tool_msgs) < 2:
            return iter(
                [
                    _chunk(
                        tool_name="ghost_tool",
                        arguments='{"q": "x"}',
                        call_id=f"c{len(tool_msgs) + 1}",
                        finish="tool_calls",
                    )
                ]
            )
        return iter([_chunk(content="Still unavailable.", finish="stop")])

    pieces, requests, executed, error = _run_stream(
        monkeypatch,
        [reply, reply, reply],
        steering_drain=lambda: steering.pop(0) if steering else [],
    )

    assert error is None
    assert len(executed) == 2
    assert [r["stream"] for r in requests] == [True, True, True]
    assert pieces == ["Still unavailable."]


def test_declared_tool_followup_400_still_retries_non_streaming_once(monkeypatch):
    """A valid declared tool preserves the bare-400 non-streaming follow-up fallback."""
    valid_call = [_chunk(tool_name="lookup", arguments='{"query": "x"}', finish="tool_calls")]

    def refuse_stream(params):
        assert params["stream"]
        err = RuntimeError("refused")
        err.status_code = 400
        raise err

    def plain_answer(params):
        assert not params["stream"]
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="the answer", tool_calls=None),
                    finish_reason="stop",
                )
            ],
            usage=None,
        )

    pieces, requests, executed, error = _run_stream(
        monkeypatch, [valid_call, refuse_stream, plain_answer]
    )

    assert error is None
    assert executed == [("lookup", {"query": "x"})]
    assert [r["stream"] for r in requests] == [True, True, False]
    assert pieces == ["the answer"]


@pytest.mark.parametrize(
    "model,expected_repairs,expected_execs",
    [
        ("openai/local-model", 0, ["ghost_tool"]),
        ("ollama/llama3", 2, []),
    ],
)
def test_ollama_vs_non_ollama_unknown_tool_single_recovery_request_count(
    monkeypatch, model, expected_repairs, expected_execs
):
    """Single unknown-tool recovery takes 2 requests for both Ollama and non-Ollama."""
    requests, executed = [], []

    def completion(**params):
        requests.append(params)
        if len(requests) == 1:
            return _plain_dict(
                tool_name="ghost_tool", arguments='{"q": "x"}', call_id="c1", finish="tool_calls"
            )
        return _plain_dict(content="That tool does not exist.", finish="stop")

    monkeypatch.setattr("litellm.completion", completion)
    monkeypatch.setattr("praisonaiagents.llm.llm.check_model_request", lambda *a: None)
    llm = LLM(model=model, api_key="sk-test", max_retries=0)
    assert llm.max_tool_repairs == expected_repairs

    answer = llm.get_response(
        "go",
        tools=[lookup],
        execute_tool_fn=lambda name, args, **kw: executed.append(name) or {"error": "not found"},
        stream=False,
        verbose=False,
    )

    assert answer == "That tool does not exist."
    assert len(requests) == 2
    assert executed == expected_execs


def test_trimmed_batch_retaining_only_valid_tool_allows_400_fallback(monkeypatch):
    """If split_at_tool_limit trims an unknown tool out, next round keeps bare-400 fallback."""
    round1 = [_chunk(tool_name="lookup", arguments='{"query": "a"}', call_id="c1", finish="tool_calls")]
    round2_mixed = [
        _multi_call_chunk(
            [
                ("lookup", '{"query": "b"}', "c2"),
                ("ghost_tool", '{"q": "x"}', "c3"),
            ],
            finish="tool_calls",
        )
    ]

    def refuse_stream(params):
        assert params["stream"]
        err = RuntimeError("refused")
        err.status_code = 400
        raise err

    def plain_answer(params):
        assert not params["stream"]
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="recovered after trim", tool_calls=None),
                    finish_reason="stop",
                )
            ],
            usage=None,
        )

    pieces, requests, executed, error = _run_stream(
        monkeypatch,
        [round1, round2_mixed, refuse_stream, plain_answer],
        max_tool_calls_per_turn=2,
        max_iterations=5,
    )

    assert error is None
    assert executed == [("lookup", {"query": "a"}), ("lookup", {"query": "b"})]
    assert [r["stream"] for r in requests] == [True, True, True, False]
    assert pieces == ["recovered after trim"]


def test_distinct_malformed_json_arguments_do_not_falsely_trigger_stall(monkeypatch):
    """Two different unparseable JSON attempts must not share a fingerprint and stall early."""
    attempt1 = [_chunk(tool_name="lookup", arguments="{bad_1", call_id="c1", finish="tool_calls")]
    attempt2 = [_chunk(tool_name="lookup", arguments="{bad_2", call_id="c2", finish="tool_calls")]
    attempt3 = [_chunk(tool_name="lookup", arguments='{"query": "ok"}', call_id="c3", finish="tool_calls")]
    final_reply = [_chunk(content="recovered", finish="stop")]

    pieces, requests, executed, error = _run_stream(
        monkeypatch,
        [attempt1, attempt2, attempt3, final_reply],
        max_tool_calls_per_turn=5,
        max_iterations=5,
    )

    assert error is None
    assert executed == [("lookup", {"query": "ok"})]
    assert [r["stream"] for r in requests] == [True, True, True, True]
    assert all("tools" in r for r in requests)
    assert pieces == ["recovered"]

    llm = LLM(model="openai/local-model", api_key="sk-test", max_retries=0)
    fp1 = llm._tool_call_fingerprint(
        [{"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{bad_1"}}]
    )
    fp2 = llm._tool_call_fingerprint(
        [{"id": "c2", "type": "function", "function": {"name": "lookup", "arguments": "{bad_2"}}]
    )
    fp1_repeat = llm._tool_call_fingerprint(
        [{"id": "c9", "type": "function", "function": {"name": "lookup", "arguments": "{bad_1"}}]
    )
    assert fp1 != fp2
    assert fp1 == fp1_repeat


@pytest.mark.parametrize("schema_param", ["output_json", "output_pydantic"])
def test_stall_finalisation_forwards_structured_output_schema(monkeypatch, schema_param):
    """Repeated-invalid-tool stall finalisation preserves output_json / output_pydantic."""

    class AnswerSchema(BaseModel):
        status: str

    def reply(params):
        if not params.get("tools"):
            return _plain_dict(content='{"status": "unavailable"}')
        return iter(
            [
                _chunk(
                    tool_name="ghost_tool",
                    arguments='{"q": "x"}',
                    call_id=f"c{len(params['messages'])}",
                    finish="tool_calls",
                )
            ]
        )

    pieces, requests, executed, error = _run_stream(
        monkeypatch,
        [reply, reply, reply],
        model="gpt-4o",
        max_tool_calls_per_turn=5,
        max_iterations=5,
        **{schema_param: AnswerSchema},
    )

    assert error is None
    assert executed == [("ghost_tool", {"q": "x"})]
    assert [r["stream"] for r in requests] == [True, True, False]
    assert "tools" not in requests[-1]
    assert requests[-1].get("response_format", {}).get("type") == "json_schema"
    assert requests[-1]["response_format"]["json_schema"]["name"] == "AnswerSchema"
    assert pieces == ['{"status": "unavailable"}']


def test_agent_litellm_stream_unknown_tool_followup_400_sends_two_requests(monkeypatch):
    """End-to-end Agent.start(stream=True) on LiteLLM sends 2 requests, matching native OpenAI."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _send(self, code, body, ctype="application/json"):
            data = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("content-type", ctype)
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
            seen.append(bool(req.get("stream")))
            has_tool_reply = any(m.get("role") == "tool" for m in (req.get("messages") or []))
            if has_tool_reply:
                return self._send(
                    400, json.dumps({"error": {"message": "Tool 'ghost_tool' does not exist"}})
                )
            delta = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "ghost_tool", "arguments": '{"q": "x"}'},
                    }
                ],
            }
            chunk = {"id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "local"}
            chunks = [
                dict(chunk, choices=[{"index": 0, "delta": delta, "finish_reason": None}]),
                dict(chunk, choices=[{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]),
            ]
            body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return self._send(200, body, "text/event-stream")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}/v1"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local-fake")
    monkeypatch.setenv("OPENAI_BASE_URL", base)
    monkeypatch.setenv("OPENAI_API_BASE", base)

    try:
        agent = Agent(
            name="a",
            instructions="hi",
            llm="openai/local-model",
            base_url=base,
            api_key="sk-local-fake",
            tools=[lookup],
            output="silent",
            rules=False,
        )
        seen_errors = []
        agent.on_error = seen_errors.append
        with pytest.raises(Exception, match="ghost_tool"):
            list(agent.start("go", stream=True))
    finally:
        server.shutdown()
        server.server_close()

    assert seen == [True, True]
    assert len(seen_errors) == 1
