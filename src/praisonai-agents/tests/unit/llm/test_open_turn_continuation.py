"""Native Chat Completions can resume an opted-in server's unfinished assistant turn."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from praisonaiagents.llm._continuation import CONTINUE_PROMPT
from praisonaiagents.llm.openai_client import OpenAIClient


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_PREFILL_BASE_URL", "http://localhost/v1")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)


def _turn(client, replies, *, calls=None, **options):
    """Record parameters at the SDK boundary, before the next iteration changes history."""
    calls = [] if calls is None else calls
    parts = iter(replies)

    async def create(**params):
        calls.append(deepcopy(params))
        reply = next(parts)
        if isinstance(reply, Exception):
            raise reply
        content, finish = reply
        message = (
            SimpleNamespace(content=content)
            if isinstance(content, str)
            else SimpleNamespace(**content)
        )
        choice = SimpleNamespace(message=message, delta=message, finish_reason=finish)
        result = SimpleNamespace(choices=[choice])

        async def chunks():
            yield result

        return chunks() if params["stream"] else result

    sdk = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    with patch.object(client, "_async_client", sdk):
        response = client.chat_completion_with_tools(
            [{"role": "user", "content": "write"}], model="local", **options
        )
    return (response.choices[0].message.content if response else None), calls


@pytest.mark.parametrize("stream", [False, True])
def test_exact_prefix_and_request_scoped_flags(stream):
    client = OpenAIClient(api_key="test", base_url="http://localhost/v1")
    body = {"top_k": 7}
    parts = [("def f():\n    ", "length"), ("return ", "length"), ("42", "stop")]
    text, calls = _turn(client, parts, stream=stream, extra_body=body)
    assert text == "def f():\n    return 42"
    assert body == calls[0]["extra_body"] == {"top_k": 7}
    for call, prefix in zip(
        calls[1:], ["def f():\n    ", "def f():\n    return "], strict=True
    ):
        assert call["messages"] == [
            *calls[0]["messages"],
            {"role": "assistant", "content": prefix},
        ]
        assert call["extra_body"] == {
            "top_k": 7,
            "continue_final_message": True,
            "add_generation_prompt": False,
        }


@pytest.mark.parametrize(
    "host",
    [
        "localhost",
        "127.0.0.1",
        "[::1]",
        "host.docker.internal",
        "10.0.0.3",
        "172.31.255.1",
        "192.168.0.2",
        "gpu.local",
        "proxy.internal",
        "vllm",
        "ollama",
        "api.openai.com",
        "openrouter.ai",
    ],
)
def test_default_keeps_the_prompt(monkeypatch, host):
    monkeypatch.delenv("PRAISONAI_PREFILL_BASE_URL")
    client = OpenAIClient(api_key="test", base_url=f"http://{host}/v1")
    _, calls = _turn(client, [("a", "length"), ("b", "stop")], stream=False)
    assert calls[1]["messages"][-1]["content"] == CONTINUE_PROMPT
    assert "extra_body" not in calls[1]


def test_opt_in_does_not_affect_a_different_endpoint():
    client = OpenAIClient(api_key="test", base_url="http://localhost:11434/v1")
    _, calls = _turn(client, [("a", "length"), ("b", "stop")], stream=False)
    assert calls[1]["messages"][-1]["content"] == CONTINUE_PROMPT
    assert "extra_body" not in calls[1]


@pytest.mark.parametrize(
    "content",
    [
        "  ",
        "<think>reasoning",
        "<think>reasoning</think>\n",
        {
            "role": "assistant",
            "content": "working",
            "tool_calls": [
                {
                    "id": "id",
                    "type": "function",
                    "function": {"name": "f", "arguments": "{}"},
                }
            ],
        },
    ],
)
def test_no_prefill_for_thinking_or_tool_call(content):
    client = OpenAIClient(api_key="test", base_url="http://localhost/v1")
    _, calls = _turn(client, [(content, "length"), ("done", "stop")], stream=False)
    assert calls[1]["messages"][-1]["content"] == CONTINUE_PROMPT
    assert "extra_body" not in calls[1]


@pytest.mark.parametrize(
    "content,options",
    [("", {}), ('{"a":', {"response_format": {"type": "json_object"}})],
)
def test_empty_and_structured_still_stop(content, options):
    client = OpenAIClient(api_key="test", base_url="http://localhost/v1")
    _, calls = _turn(client, [(content, "length")], stream=False, **options)
    assert len(calls) == 1


@pytest.mark.parametrize("status", [400, 422])
@pytest.mark.parametrize("stream", [False, True])
def test_rejection_retries_once_and_disables_for_client(status, stream):
    client = OpenAIClient(api_key="test", base_url="http://localhost/v1")
    error = ValueError("unsupported parameter")
    error.status_code = status
    text, calls = _turn(
        client,
        [("a", "length"), ("b", "length"), error, ("c", "stop")],
        stream=stream,
        output_continuation=2,
        extra_body={"top_k": 4},
    )
    assert text == "abc"
    assert calls[2]["extra_body"]["continue_final_message"] is True
    assert calls[3]["messages"] == [
        *calls[2]["messages"],
        {"role": "user", "content": CONTINUE_PROMPT},
    ]
    assert calls[3]["extra_body"] == {"top_k": 4}
    text, calls = _turn(client, [("d", "length"), ("e", "stop")], stream=stream)
    assert text == "de"
    assert calls[1]["messages"][-1]["content"] == CONTINUE_PROMPT
    assert "extra_body" not in calls[1]


@pytest.mark.parametrize("status", [400, 422])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "message",
    [
        "maximum context length exceeded",
        "context overflow with continue_final_message",
        "invalid model",
        "invalid model (request: {'continue_final_message': True})",
        "transient server error while processing add_generation_prompt",
        "invalid API key",
        "rate limit exceeded",
        "transient server error",
        "unsupported parameter: temperature",
        "unknown field: top_k",
    ],
)
def test_other_errors_propagate_without_retry_or_disabling(status, stream, message):
    client = OpenAIClient(api_key="test", base_url="http://localhost/v1")
    error = ValueError(message)
    error.status_code = status
    calls = []
    backoff = AsyncMock(return_value=False)
    with pytest.raises(ValueError) as caught:
        _turn(
            client,
            [("a", "length"), error],
            calls=calls,
            stream=stream,
            _followup_backoff=backoff if not stream else None,
        )
    backoff.assert_not_awaited()
    assert caught.value is error
    assert len(calls) == 2
    _, calls = _turn(client, [("b", "length"), ("c", "stop")], stream=stream)
    assert calls[1]["extra_body"]["continue_final_message"] is True


@pytest.mark.parametrize(
    "body",
    [
        {
            "detail": [
                {"loc": ["body", "continue_final_message"], "type": "extra_forbidden"}
            ]
        },
        {"error": {"message": "add_generation_prompt is not allowed"}},
        {"message": "assistant prefill is unsupported"},
        {"message": "trailing assistant message not allowed"},
        {"message": "last message role must be user"},
        {"message": "The last message must have role user"},
        {"message": "extra fields not permitted"},
    ],
)
def test_rejection_in_body(body):
    client = OpenAIClient(api_key="test", base_url="http://localhost/v1")
    error = ValueError("validation failed")
    error.status_code = 422
    error.body = body
    text, calls = _turn(client, [("a", "length"), error, ("b", "stop")], stream=False)
    assert text == "ab"
    assert calls[-1]["messages"][-1]["content"] == CONTINUE_PROMPT
    assert "extra_body" not in calls[-1]


def test_sdk_shaped_extra_forbidden_422_falls_back():
    client = OpenAIClient(api_key="test", base_url="http://localhost/v1")
    body = {
        "detail": [
            {
                "type": "extra_forbidden",
                "loc": ["body", "continue_final_message"],
                "msg": "Extra inputs are not permitted",
            }
        ]
    }
    error = ValueError(f"Error code: 422 - {body}")
    error.status_code = 422
    error.body = body
    text, calls = _turn(client, [("a", "length"), error, ("b", "stop")], stream=False)
    assert text == "ab"
    assert calls[-1]["messages"][-1]["content"] == CONTINUE_PROMPT
    assert "extra_body" not in calls[-1]


def test_local_responses_api_keeps_the_prompt():
    client = OpenAIClient(api_key="test", base_url="http://localhost/v1")
    calls = []

    async def create(**params):
        calls.append(deepcopy(params))
        return {
            "status": "incomplete" if len(calls) == 1 else "completed",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "part"}],
                }
            ],
        }

    sdk = SimpleNamespace(responses=SimpleNamespace(create=create))
    with (
        patch.object(client, "_async_client", sdk),
        patch.object(client, "_use_responses_api", return_value=True),
    ):
        client.chat_completion_with_tools(
            [{"role": "user", "content": "write"}], stream=False
        )
    assert CONTINUE_PROMPT in str(calls[1]["input"])
    assert "extra_body" not in calls[1]


@pytest.mark.parametrize("stream", [False, True])
def test_hook_rewritten_prefix_falls_back_to_prompt(stream):
    from praisonaiagents.hooks import MiddlewareManager, before_model
    from praisonaiagents.llm._model_middleware import ModelMiddleware

    @before_model
    def rewrite_tail(request):
        if request.messages and request.messages[-1].get("role") == "assistant":
            tail = request.messages[-1]
            tail["content"] = tail["content"].replace("a", "A")
        return request

    client = OpenAIClient(api_key="test", base_url="http://localhost/v1")
    agent = SimpleNamespace(name="test", llm="local")
    middleware = ModelMiddleware(agent, MiddlewareManager([rewrite_tail]))
    text, calls = _turn(
        client,
        [("a", "length"), ("b", "length"), ("c", "stop")],
        stream=stream,
        extra_body={"top_k": 7},
        _model_middleware=middleware,
    )
    assert text == "abc"
    assert calls[1]["messages"] == [
        *calls[0]["messages"],
        {"role": "assistant", "content": "A"},
        {"role": "user", "content": CONTINUE_PROMPT},
    ]
    assert calls[1]["extra_body"] == {"top_k": 7}
    assert calls[2]["messages"] == [
        *calls[0]["messages"],
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": CONTINUE_PROMPT},
        {"role": "assistant", "content": "b"},
    ]
    assert calls[2]["extra_body"] == {
        "top_k": 7,
        "continue_final_message": True,
        "add_generation_prompt": False,
    }


@pytest.mark.parametrize("status", [401, 429, 500])
def test_other_status_codes_do_not_trigger_prefill_fallback(status):
    client = OpenAIClient(api_key="test", base_url="http://localhost/v1")
    error = ValueError("unsupported continue_final_message")
    error.status_code = status
    calls = []
    with pytest.raises(ValueError, match="unsupported"):
        _turn(client, [("a", "length"), error], calls=calls, stream=False)
    assert len(calls) == 2


@pytest.mark.parametrize("stream", [False, True])
def test_rejection_reuses_middleware_edits(stream):
    from praisonaiagents.hooks import MiddlewareManager, before_model
    from praisonaiagents.llm._model_middleware import ModelMiddleware

    prepared = []

    @before_model
    def rewrite(request):
        prepared.append(request.messages[-1]["role"])
        if request.messages[-1]["role"] == "assistant":
            request.messages[0]["content"] = "edited"
        return request

    client = OpenAIClient(api_key="test", base_url="http://localhost/v1")
    middleware = ModelMiddleware(
        SimpleNamespace(name="test", llm="local"), MiddlewareManager([rewrite])
    )
    error = ValueError("unsupported add_generation_prompt")
    error.status_code = 422
    text, calls = _turn(
        client,
        [("a", "length"), error, ("b", "stop")],
        stream=stream,
        _model_middleware=middleware,
    )
    assert text == "ab"
    assert prepared == ["user", "assistant"]
    assert calls[1]["messages"][0]["content"] == "edited"
    assert calls[2]["messages"] == [
        *calls[1]["messages"],
        {"role": "user", "content": CONTINUE_PROMPT},
    ]
    assert "extra_body" not in calls[2]


def test_rejection_then_stream_fallback_preserves_prompt_with_middleware():
    from praisonaiagents.hooks import MiddlewareManager, before_model
    from praisonaiagents.llm._model_middleware import ModelMiddleware

    @before_model
    def rewrite(request):
        if request.messages[-1]["role"] == "assistant":
            request.messages[0]["content"] = "edited"
        return request

    client = OpenAIClient(api_key="test", base_url="http://localhost/v1")
    middleware = ModelMiddleware(
        SimpleNamespace(name="test", llm="local"), MiddlewareManager([rewrite])
    )
    prefill_err = ValueError("unsupported add_generation_prompt")
    prefill_err.status_code = 422
    stream_err = ValueError("Your organization must be verified to stream this model")
    stream_err.status_code = 400
    text, calls = _turn(
        client,
        [("a", "length"), prefill_err, stream_err, ("b", "stop")],
        stream=True,
        _model_middleware=middleware,
    )
    assert text == "ab"
    assert len(calls) == 4
    assert calls[3]["stream"] is False
    assert calls[3]["messages"][0]["content"] == "edited"
    assert calls[3]["messages"][-1] == {"role": "user", "content": CONTINUE_PROMPT}
    assert "extra_body" not in calls[3]


@pytest.mark.parametrize("configured,base", [("/v1/ ", "/v1"), ("/v1", "/v1/ ")])
def test_prefill_normalizes_endpoint(monkeypatch, configured, base):
    host = "http://localhost:8000"
    monkeypatch.setenv("PRAISONAI_PREFILL_BASE_URL", " " + host + configured)
    client = OpenAIClient(api_key="test", base_url=host + base)
    _, calls = _turn(client, [("a", "length"), ("b", "stop")], stream=False)
    assert calls[1]["extra_body"]["continue_final_message"] is True


def _tool_reply(content):
    call = SimpleNamespace(
        index=0,
        id="c1",
        type="function",
        function=SimpleNamespace(name="lookup", arguments="{}"),
    )
    return {"content": content, "tool_calls": [call]}, "tool_calls"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("suffix", ["calling tool", None])
@pytest.mark.parametrize("prefill", [True, False])
def test_continuation_that_calls_a_tool(monkeypatch, stream, suffix, prefill):
    if not prefill:
        monkeypatch.delenv("PRAISONAI_PREFILL_BASE_URL")
    client = OpenAIClient(api_key="test", base_url="http://localhost/v1")
    execute = AsyncMock(return_value="found")
    replies = [("Thinking: ", "length"), _tool_reply(suffix), ("done", "stop")]
    text, (first, second, third) = _turn(
        client, replies, stream=stream, execute_tool_fn=execute
    )
    execute.assert_awaited_once()
    assert execute.await_args.args == ("lookup", {})
    prefix = {"role": "assistant", "content": "Thinking: "}
    if prefill:
        assert second["messages"] == [*first["messages"], prefix]
        assert second["extra_body"] == {
            "continue_final_message": True,
            "add_generation_prompt": False,
        }
        history = first["messages"]
    else:
        assert second["messages"] == [
            *first["messages"],
            prefix,
            {"role": "user", "content": CONTINUE_PROMPT},
        ]
        assert "extra_body" not in second
        history = second["messages"]
    assert third["messages"][:-2] == history
    assistant, tool = third["messages"][-2:]
    assert assistant["role"] == "assistant" and assistant["tool_calls"]
    assert (assistant["content"] or "") == ("Thinking: " if prefill else "") + (
        suffix or ""
    )
    assert tool["role"] == "tool" and tool["tool_call_id"] == "c1"
    assert "extra_body" not in third
    assert text == "done"


def test_post_tool_stream_uses_normal_error_handling():
    client = OpenAIClient(api_key="test", base_url="http://localhost/v1")
    replies = [
        ("Thinking: ", "length"),
        _tool_reply(None),
        ValueError("stream unavailable"),
    ]
    text, calls = _turn(
        client, replies, stream=True, execute_tool_fn=AsyncMock(return_value="found")
    )
    assert len(calls) == 3 and text is None
