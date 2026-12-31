"""Final answers and usage at the per-turn tool-call limit."""
import asyncio
import json
import re
from dataclasses import replace

import pytest

pytest.importorskip("litellm")


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.chdir(tmp_path)


def _litellm():
    import litellm
    return litellm


def _resp(message, completion_tokens=2):
    return _litellm().ModelResponse(
        choices=[{"message": message, "finish_reason": "stop", "index": 0}],
        usage={"prompt_tokens": 4, "completion_tokens": completion_tokens,
               "total_tokens": 4 + completion_tokens})


def _lookup(n: int) -> str:
    "lookup"
    return f"fact{n}"


def _install(monkeypatch, final_call_fails=False):
    calls = []

    def respond(kwargs):
        calls.append(kwargs)
        if kwargs.get("tool_choice") == "none" or not kwargs.get("tools"):
            if final_call_fails:
                raise RuntimeError("provider down")
            seen = [m["content"] for m in kwargs["messages"] if m.get("role") == "tool"]
            return _resp({"role": "assistant", "content": "ANSWER from " + ",".join(seen)},
                         completion_tokens=9)
        n = len(calls)
        content = "Looking up." if kwargs["model"].startswith("ollama") else ""
        return _resp({"role": "assistant", "content": content, "tool_calls": [{
            "id": f"c{n}", "type": "function",
            "function": {"name": "_lookup", "arguments": json.dumps({"n": n})}}]})

    async def arespond(*a, **k):
        return respond(k)

    monkeypatch.setattr(_litellm(), "completion", lambda *a, **k: respond(k))
    monkeypatch.setattr(_litellm(), "acompletion", arespond)
    return calls


def test_budget_stop_is_not_swallowed(monkeypatch):
    from praisonaiagents.errors import BudgetExceededError
    from praisonaiagents.llm.llm import LLM
    llm = LLM(model="anthropic/claude-3-haiku-20240307")

    def boom(**params):
        raise BudgetExceededError("over budget")

    monkeypatch.setattr(llm, "_completion_with_retry", boom)
    with pytest.raises(BudgetExceededError):
        llm._answer_after_tool_limit(
            [{"role": "tool", "content": "fact1"}], 10, ["fact1"], None, None, {})


def test_final_call_keeps_chat_completion_schema(monkeypatch):
    from praisonaiagents.llm.llm import LLM
    llm = LLM(model="anthropic/claude-3-haiku-20240307")
    seen = {}

    def fake(**params):
        seen.update(params)
        return {"choices": [{"message": {"content": "{}"}}]}

    from praisonaiagents.llm import model_capabilities
    monkeypatch.setattr(model_capabilities, "supports_structured_outputs", lambda model: True)
    monkeypatch.setattr(llm, "_completion_with_retry", fake)

    schema = {"type": "object", "properties": {}}
    llm._answer_after_tool_limit([{"role": "tool", "content": "x"}], 10, ["x"], None, None,
                                 {"output_pydantic": schema})
    assert seen["response_format"]["json_schema"]["schema"] == {**schema, "additionalProperties": False, "required": []}


def _run(mode):
    from praisonaiagents import Agent
    agent = Agent(instructions="x", model="anthropic/claude-3-haiku-20240307",
                  tools=[_lookup], output="silent")
    return agent.start("go") if mode == "sync" else asyncio.run(agent.astart("go"))


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_limit_asks_model_for_final_answer_from_results(monkeypatch, mode):
    calls = _install(monkeypatch)
    result = _run(mode)
    assert result.startswith("ANSWER from")
    for n in range(1, 11):  # every gathered result reached the model
        assert re.search(rf"\bfact{n}\b", result), n
    assert "Tool call limit reached" not in result
    final = [c for c in calls if c.get("tool_choice") == "none"]
    assert len(final) == 1  # bounded: exactly one extra call


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_failed_final_call_returns_gathered_results(monkeypatch, mode):
    from praisonaiagents.llm.llm import LLM
    decide = LLM.resolve_failover_decision  # retried as usual, without the back-off wait
    monkeypatch.setattr(LLM, "resolve_failover_decision", lambda *args: replace(decide(*args), backoff_ms=0))
    _install(monkeypatch, final_call_fails=True)
    result = _run(mode)
    assert "Tool call limit reached" in result
    for n in range(1, 11):
        assert re.search(rf"\bfact{n}\b", result), n


def _execute_lookup(name, args, *_, **kwargs):
    assert name == "_lookup"
    return _lookup(**args)


def _get_response(llm, mode, **kwargs):
    kwargs.setdefault("max_tool_calls_per_turn", 1)
    kwargs.update(stream=False, verbose=False, tools=[_lookup], execute_tool_fn=_execute_lookup)
    if mode == "async":
        return asyncio.run(llm.get_response_async("go", **kwargs))
    return llm.get_response("go", **kwargs)


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_zero_tool_cap_skips_final_request(monkeypatch, mode):
    from praisonaiagents.llm.llm import LLM
    calls = _install(monkeypatch)
    llm = LLM(model="anthropic/claude-3-haiku-20240307")
    answer = _get_response(llm, mode, max_tool_calls_per_turn=0)
    assert "Tool call limit reached (0 calls)" in answer
    assert len(calls) == 1


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_cap_returns_usage_from_the_answer(monkeypatch, mode):
    from praisonaiagents.llm.llm import LLM
    calls = _install(monkeypatch)
    llm = LLM(model="anthropic/claude-3-haiku-20240307")
    tracked = []
    track = llm._track_token_usage

    def track_usage(response, model):
        tracked.append(response.usage.completion_tokens)
        return track(response, model)

    monkeypatch.setattr(llm, "_track_token_usage", track_usage)
    from praisonaiagents.streaming.events import StreamEventType

    events = []
    answer, usage = _get_response(llm, mode, return_token_usage=True,
                                  emit_events=True, stream_callback=events.append)
    assert "fact1" in answer
    assert [event.content for event in events if event.type == StreamEventType.DELTA_TEXT] == [answer]
    assert tracked == [2, 2, 9]
    assert usage.completion_tokens == 9
    assert len(calls) == 3
    assert llm._last_stop_reason == "max_steps"


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_responses_api_cap_stays_on_the_same_api(monkeypatch, mode):
    from praisonaiagents.llm.llm import LLM
    from praisonaiagents.llm import model_capabilities

    monkeypatch.setattr(model_capabilities, "supports_structured_outputs", lambda model: True)
    calls = []
    schema = {"type": "object", "properties": {"fact": {"type": "string"}},
              "required": ["fact"], "additionalProperties": False}

    def respond(**params):
        calls.append(params)
        n = len(calls)
        if params.get("tool_choice") == "none":
            assert params["text"]["format"]["schema"] == schema
            outputs = [m["output"] for m in params["input"]
                       if m.get("type") == "function_call_output"]
            assert len(outputs) == 1 and "fact1" in outputs[0]
            output = {"type": "message", "content": [
                {"type": "output_text", "text": '{"fact":"fact1"}'}]}
        else:
            output = {"type": "function_call", "call_id": f"call_{n}", "name": "_lookup",
                      "arguments": json.dumps({"n": n})}
        return {"status": "completed", "output": [output],
                "usage": {"input_tokens": 4, "output_tokens": n, "total_tokens": 4 + n}}

    async def arespond(**params):
        return respond(**params)

    def unexpected(**params):
        pytest.fail("The Responses turn must not switch to Chat Completions")

    monkeypatch.setattr(_litellm(), "responses", respond)
    monkeypatch.setattr(_litellm(), "aresponses", arespond)
    monkeypatch.setattr(_litellm(), "completion", unexpected)
    monkeypatch.setattr(_litellm(), "acompletion", unexpected)

    llm = LLM(model="gpt-4o-mini")
    answer, usage = _get_response(llm, mode, output_pydantic=schema, return_token_usage=True)
    assert json.loads(answer) == {"fact": "fact1"}
    assert len(calls) == usage.completion_tokens == 3
    assert llm._last_stop_reason == "max_steps"


@pytest.mark.parametrize("mode", ["sync", "async", "stream-fallback"])
def test_ollama_fallback_returns_current_turn_result(monkeypatch, mode):
    from praisonaiagents.llm.llm import LLM
    calls = _install(monkeypatch, final_call_fails=True)
    llm = LLM(model="ollama_chat/llama3.2", max_retries=0)
    history = [{"role": "user", "content": "old prompt"},
               {"role": "tool", "tool_call_id": "old", "content": "old fact"}]
    if mode == "stream-fallback":
        result = "".join(llm.get_response_stream(
            "go", tools=[_lookup], max_tool_calls_per_turn=1, chat_history=history,
            execute_tool_fn=_execute_lookup))
    else:
        result = _get_response(llm, mode, chat_history=history)
    assert "Tool call limit reached" in result
    assert "fact1" in result
    assert "old fact" not in result
    assert len(calls) == 3


@pytest.mark.parametrize("mode", ["sync", "async", "stream-fallback"])
def test_cancel_at_tool_limit_skips_final_request(monkeypatch, mode):
    from threading import Event

    from praisonaiagents.llm.llm import LLM, _bind_agent_request_limiter

    calls = _install(monkeypatch)
    cancel = Event()

    class Limiter:
        def acquire(self):
            if len(calls) == 2:
                cancel.set()

        async def acquire_async(self):
            self.acquire()

    llm = LLM(model="ollama_chat/llama3.2", max_retries=0)
    with _bind_agent_request_limiter(llm, Limiter(), cancel):
        if mode == "stream-fallback":
            result = "".join(llm.get_response_stream(
                "go", tools=[_lookup], max_tool_calls_per_turn=1,
                execute_tool_fn=_execute_lookup, cancel_token=cancel))
        else:
            result = _get_response(llm, mode, cancel_token=cancel)
    assert cancel.is_set()
    assert len(calls) == 2
    assert result.endswith("Task interrupted: user")
    assert "Tool call limit reached" not in result


def test_stream_follow_up_answers_at_cap(monkeypatch):
    from praisonaiagents.llm.llm import LLM
    calls = _install(monkeypatch)
    respond = _litellm().completion

    def complete(**params):
        if not params["stream"]:
            return respond(**params)
        calls.append(params)
        return iter([_litellm().ModelResponseStream(
            choices=[{"index": 0, "finish_reason": "tool_calls",
                                   "delta": {"tool_calls": [{"index": 0, "id": "c1",
                                      "type": "function", "function": {
                                          "name": "_lookup", "arguments": '{"n":1}'}}]}}])])

    monkeypatch.setattr(_litellm(), "completion", complete)
    llm = LLM(model="groq/llama-3.1-8b-instant")
    result = "".join(llm.get_response_stream(
        "go", tools=[_lookup], max_tool_calls_per_turn=1,
        execute_tool_fn=_execute_lookup))
    assert result.startswith("ANSWER from")
    assert "fact1" in result
    assert len(calls) == 3
