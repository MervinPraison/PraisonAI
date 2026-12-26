"""Gap 1 of #6735: the async litellm tool loop must match the sync loop.

A two-tool chain must produce the same llm_calls, tools_ran and result for
chat and achat, with stream set to False and to True.
"""

import pytest

from praisonaiagents import Agent

ModelResponse = pytest.importorskip("litellm").ModelResponse
ModelResponseStream = pytest.importorskip("litellm.types.utils").ModelResponseStream


def _tool_call(name, call_id):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": "{}"},
    }


def _reply(messages, tools):
    if not tools:
        return "answered WITHOUT tools offered", []
    # Tool result messages may not carry a function name, so count them.
    done = sum(1 for m in messages if m.get("role") == "tool")
    if done < 1:
        return "", [_tool_call("step_a", "call_a")]
    if done < 2:
        return "", [_tool_call("step_b", "call_b")]
    return "final: did A and B", []


def _make_response(content, tool_calls):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return ModelResponse(
        choices=[{
            "index": 0,
            "message": message,
            "finish_reason": "tool_calls" if tool_calls else "stop",
        }]
    )


def _make_stream(content, tool_calls):
    delta = {"role": "assistant", "content": content}
    if tool_calls:
        delta["tool_calls"] = [
            {
                "index": i,
                "id": tc["id"],
                "type": "function",
                "function": tc["function"],
            }
            for i, tc in enumerate(tool_calls)
        ]
    return iter([
        ModelResponseStream(
            choices=[{"index": 0, "delta": delta, "finish_reason": None}]
        )
    ])


def _make_async_stream(content, tool_calls):
    async def _gen():
        for chunk in _make_stream(content, tool_calls):
            yield chunk
    return _gen()


def _install(monkeypatch, agent, recorder, responses=None):
    recorder["requests"] = []
    llm = agent.llm_instance
    monkeypatch.setattr(llm, "_supports_responses_api", lambda: False)
    monkeypatch.setattr(llm, "_supports_streaming_tools", lambda: True)
    # anthropic/claude-x uses AnthropicAdapter, which disables streaming
    # even when _supports_streaming_tools is patched.
    if getattr(llm, "_provider_adapter", None) is not None:
        monkeypatch.setattr(llm._provider_adapter, "supports_streaming", lambda: True)

    def _record_reply(kwargs):
        recorder["calls"] += 1
        recorder["streams"].append(bool(kwargs.get("stream")))
        recorder["requests"].append(list(kwargs["messages"]))
        if responses is not None:
            return next(responses)
        return _reply(kwargs["messages"], kwargs.get("tools"))

    def _completion_with_retry(**kwargs):
        content, tool_calls = _record_reply(kwargs)
        if kwargs.get("stream"):
            return _make_stream(content, tool_calls)
        return _make_response(content, tool_calls)

    async def _acompletion_with_retry(**kwargs):
        content, tool_calls = _record_reply(kwargs)
        if kwargs.get("stream"):
            return _make_async_stream(content, tool_calls)
        return _make_response(content, tool_calls)

    monkeypatch.setattr(llm, "_completion_with_retry", _completion_with_retry)
    monkeypatch.setattr(llm, "_acompletion_with_retry", _acompletion_with_retry)


def _collect(result):
    if result is None or isinstance(result, str):
        return result
    return "".join(str(c) for c in result)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["no_stream", "stream"])
async def test_chat_and_achat_two_tool_chain_parity(monkeypatch, tmp_path, stream):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    tools_ran = []

    def step_a():
        """Run step A."""
        tools_ran.append("a")
        return "A done"

    def step_b():
        """Run step B."""
        tools_ran.append("b")
        return "B done"

    sync_recorder = {"calls": 0, "streams": []}
    sync_agent = Agent(
        name="w",
        llm="anthropic/claude-x",
        tools=[step_a, step_b],
        output="silent",
        api_key="test-key",
    )
    _install(monkeypatch, sync_agent, sync_recorder)
    sync_result = _collect(sync_agent.chat("do A then B", stream=stream))
    sync_tools = list(tools_ran)

    tools_ran.clear()
    async_recorder = {"calls": 0, "streams": []}
    async_agent = Agent(
        name="w",
        llm="anthropic/claude-x",
        tools=[step_a, step_b],
        output="silent",
        api_key="test-key",
    )
    _install(monkeypatch, async_agent, async_recorder)
    async_result = _collect(await async_agent.achat("do A then B", stream=stream))
    async_tools = list(tools_ran)

    assert sync_recorder["calls"] == async_recorder["calls"]
    assert sync_tools == async_tools
    assert sync_result == async_result
    assert async_recorder["calls"] == 3
    assert async_tools == ["a", "b"]
    assert async_result == "final: did A and B"
    if stream:
        assert sync_recorder["streams"] and all(sync_recorder["streams"])
        assert async_recorder["streams"] and all(async_recorder["streams"])
    else:
        assert sync_recorder["streams"] and not any(sync_recorder["streams"])
        assert async_recorder["streams"] and not any(async_recorder["streams"])


def _agent_with_history(monkeypatch, tmp_path, responses=None, a_results=None, model="anthropic/claude-x", **options):
    from praisonaiagents.session import DefaultSessionStore

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    executed = []

    def step_a():
        """Read the first fixture."""
        executed.append("a")
        return 7 if a_results is None else next(a_results)

    def step_b():
        """Read the second fixture."""
        executed.append("b")
        return 11

    agent = Agent(
        name="test", model=model, tools=[step_a, step_b],
        output="silent", api_key="test-key", **options,
    )
    agent._session_store = DefaultSessionStore(session_dir=str(tmp_path))
    agent._session_id = "tool-history"
    recorder = {"calls": 0, "streams": []}
    _install(monkeypatch, agent, recorder, responses)
    return agent, recorder["requests"], executed


@pytest.mark.asyncio
@pytest.mark.parametrize(("entry", "stream"), [
    ("chat", False), ("chat", True), ("achat", False), ("achat", True), ("iter_stream", True),
])
async def test_followup_replays_each_tool_exchange_once(monkeypatch, tmp_path, entry, stream):
    from praisonaiagents.config import MemoryConfig

    responses = None
    if entry == "iter_stream":
        responses = iter([
            ("Checking. ", [_tool_call("step_a", "call_a")]),
            ("", [_tool_call("step_b", "call_b")]),
            ("Done", []), ("A and B", []),
        ])
    agent, requests, executed = _agent_with_history(
        monkeypatch, tmp_path, responses, memory=MemoryConfig(history=True, auto_save="tool-history"),
    )

    async def ask(prompt):
        if entry == "iter_stream":
            return _collect(agent.iter_stream(prompt))
        if entry == "achat":
            return _collect(await agent.achat(prompt, stream=stream))
        return _collect(agent.chat(prompt, stream=stream))

    reply = await ask("Read A and B")
    stored = agent._session_store.get_chat_history("tool-history")
    answer = await ask("Which fixtures did you read?")
    assert answer == ("A and B" if entry == "iter_stream" else "final: did A and B")
    assert executed == ["a", "b"]
    assert len(requests) == 4
    for messages in (stored, requests[3]):
        calls = [call for msg in messages for call in msg.get("tool_calls") or []]
        results = [msg for msg in messages if msg["role"] == "tool"]
        assert [(call["id"], call["function"]["name"]) for call in calls] == [
            ("call_a", "step_a"), ("call_b", "step_b"),
        ]
        assert [(msg["tool_call_id"], msg["content"]) for msg in results] == [
            ("call_a", "7"), ("call_b", "11"),
        ]
    assert [msg["role"] for msg in stored] == ["user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert "".join(msg["content"] or "" for msg in stored if msg["role"] == "assistant") == reply


@pytest.mark.asyncio
@pytest.mark.parametrize(("entry", "stream"), [
    ("chat", False), ("chat", True), ("achat", False), ("achat", True), ("iter_stream", True),
])
async def test_resumed_session_keeps_its_turns_and_tool_exchanges(monkeypatch, tmp_path, entry, stream):
    from praisonaiagents.config import MemoryConfig

    async def ask(agent, prompt):
        if entry == "iter_stream":
            return _collect(agent.iter_stream(prompt))
        if entry == "achat":
            return _collect(await agent.achat(prompt, stream=stream))
        return _collect(agent.chat(prompt, stream=stream))

    memory = MemoryConfig(history=True, session_id="tool-history")
    replies = iter([r for n in range(4) for r in (("", [_tool_call("step_a", f"call_{n}")]), (f"a{n}", []))])
    agent, _, _ = _agent_with_history(monkeypatch, tmp_path, replies, memory=memory)
    for n in range(4):
        assert await ask(agent, f"q{n}") == f"a{n}"

    resumed, requests, _ = _agent_with_history(monkeypatch, tmp_path, iter([("ok", [])]), memory=memory)
    assert await ask(resumed, "now") == "ok"
    sent = [m for m in requests[0] if m["role"] != "system"]
    assert [m["role"] for m in sent] == ["user", "assistant", "tool", "assistant"] * 4 + ["user"]
    assert [m["content"] for m in sent if m["role"] == "user"] == ["q0", "q1", "q2", "q3", "now"]
    assert [m["tool_call_id"] for m in sent if m["role"] == "tool"] == [f"call_{n}" for n in range(4)]


def test_history_does_not_point_to_an_image_it_dropped(monkeypatch, tmp_path):
    image = {"type": "image", "data": "aGk=", "mime_type": "image/png"}
    agent, requests, _ = _agent_with_history(monkeypatch, tmp_path, a_results=iter([image]))
    agent.chat("Read A and B", stream=False)
    agent.chat("What was in A?", stream=False)

    def note(messages):
        return next(msg["content"] for msg in messages if msg.get("tool_call_id") == "call_a")

    # The model sees the image in the turn that made it; later turns are told it is gone.
    assert note(requests[1]) == "[tool returned media; see attached content]"
    assert any(isinstance(msg["content"], list) for msg in requests[1])
    gone = "[tool returned media; not kept in history]"
    assert note(requests[-1]) == note(agent._session_store.get_chat_history("tool-history")) == gone


@pytest.mark.asyncio
@pytest.mark.parametrize("as_async", [False, True], ids=["chat", "achat"])
async def test_tool_rounds_do_not_add_session_writes(monkeypatch, tmp_path, as_async):
    agent, _, executed = _agent_with_history(monkeypatch, tmp_path)
    agent._init_session_store()  # records the agent once per session
    writes = []
    write = agent._session_store._atomic_write_json
    monkeypatch.setattr(
        agent._session_store, "_atomic_write_json", lambda *args: writes.append(1) or write(*args))
    if as_async:
        await agent.achat("Read A and B", stream=False)
    else:
        agent.chat("Read A and B", stream=False)
    assert executed == ["a", "b"]
    assert len(agent._session_store.get_chat_history("tool-history")) == 6
    assert len(writes) == 2  # the prompt, then the tool turns, reply and run stats together


@pytest.mark.asyncio
@pytest.mark.parametrize("as_async", [False, True], ids=["chat", "achat"])
async def test_guardrail_retries_keep_tool_calls_without_rejected_text(monkeypatch, tmp_path, as_async):
    from praisonaiagents.config import GuardrailConfig

    def validate(output):
        return (False, "Revise") if "rejected" in output.raw else (True, output)

    call = _tool_call("step_a", "call_a")
    draft = "A rejected final answer long enough to end the synchronous tool loop."
    first = [("", [call]), (draft, [])] if as_async else [(draft, [call])]
    retry_calls = [_tool_call("step_b", "call_b")]
    responses = iter(first + [("", retry_calls), ("rejected again", []), ("Approved", [])])
    agent, requests, executed = _agent_with_history(
        monkeypatch, tmp_path, responses, guardrails=GuardrailConfig(validator=validate, max_retries=2),
    )
    monkeypatch.setattr(agent, "_guardrail_retry_delay", lambda attempt: 0)
    if as_async:
        reply = await agent.achat("Read both fixtures", stream=False)
    else:
        reply = agent.chat("Read both fixtures", stream=False)
    assert reply == "Approved"
    assert executed == ["a", "b"]
    stored = agent._session_store.get_chat_history("tool-history")
    for messages in (requests[-1], stored, agent.chat_history):
        assert [call["id"] for msg in messages for call in msg.get("tool_calls") or []] == ["call_a", "call_b"]
        assert [msg["tool_call_id"] for msg in messages if msg["role"] == "tool"] == ["call_a", "call_b"]
    for messages in (stored, agent.chat_history):
        assert all("rejected" not in (msg.get("content") or "") for msg in messages)


def test_interleaved_streams_keep_their_own_tool_results(monkeypatch, tmp_path):
    from contextvars import copy_context

    replies = iter([
        ("Reading A", [_tool_call("step_a", "call_a")]),
        ("Reading B", [_tool_call("step_b", "call_b")]),
        ("Done A", []), ("Done B", []),
    ])
    a, _, ran_a = _agent_with_history(monkeypatch, tmp_path, replies)
    b, _, ran_b = _agent_with_history(monkeypatch, tmp_path)
    b._session_id = "other"
    b.llm_instance = a.llm_instance

    first, second = a.iter_stream("A"), b.iter_stream("B")
    context = copy_context()
    assert context.run(next, first) == "Reading A"
    assert context.run(next, second) == "Reading B"
    assert context.run(_collect, first) == "Done A"
    assert context.run(_collect, second) == "Done B"
    assert ran_a == ["a"] and ran_b == ["b"]
    for agent, call_id in ((a, "call_a"), (b, "call_b")):
        assert [m["tool_call_id"] for m in agent.chat_history if m["role"] == "tool"] == [call_id]


def test_ephemeral_tool_stream_preserves_previous_partial_reply(monkeypatch, tmp_path):
    replies = iter([("Partial", []), ("", [_tool_call("step_a", "call_a")]), ("Done", [])])
    agent, _, executed = _agent_with_history(monkeypatch, tmp_path, replies)
    first = agent.iter_stream("Interrupt this")
    assert next(first) == "Partial"
    first.close()
    before = agent._session_store.get_chat_history("tool-history")
    assert before[-1]["content"] == "Partial"

    with agent.ephemeral():
        assert _collect(agent.iter_stream("Read A")) == "Done"

    assert executed == ["a"]
    assert agent._session_store.get_chat_history("tool-history") == before


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["chat", "achat", "iter_stream"])
async def test_deferred_note_is_not_a_completed_tool_result(monkeypatch, tmp_path, entry):
    from praisonaiagents.tools.call_executor import defer, get_deferred_resolver

    pending = defer(note="Checking A")
    replies = iter([
        ("", [_tool_call("step_a", "call_a"), _tool_call("step_b", "call_b")]),
        ("Retrying A. ", [_tool_call("step_a", "call_a")]),
        ("Done", []),
    ])
    agent, requests, executed = _agent_with_history(
        monkeypatch, tmp_path, replies, a_results=iter([pending, 7]),
    )
    resolver = get_deferred_resolver()
    try:
        if entry == "achat":
            await agent.achat("Read A and B", stream=False)
        elif entry == "chat":
            agent.chat("Read A and B", stream=False)
        else:
            _collect(agent.iter_stream("Read A and B"))

        assert [m["tool_call_id"] for m in requests[1] if m["role"] == "tool"] == ["call_a", "call_b"]
        assert resolver.is_pending(pending.handle_id)
        assert executed == ["a", "b", "a"]
        completed = ["call_b", "call_a"]
        for messages in (agent.chat_history, agent._session_store.get_chat_history("tool-history")):
            assert [c["id"] for m in messages for c in m.get("tool_calls") or []] == completed
            assert [m["tool_call_id"] for m in messages if m["role"] == "tool"] == completed
            assert all("Checking A" not in (m.get("content") or "") for m in messages)
    finally:
        resolver.cancel(pending.handle_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["chat", "achat", "iter_stream"])
@pytest.mark.parametrize("parallel", [False, True], ids=["one-by-one", "parallel"])
@pytest.mark.parametrize("ends", ["timeout", "own-payload"])
async def test_tool_without_a_result_in_time_is_not_kept(monkeypatch, tmp_path, entry, parallel, ends):
    import threading

    from praisonaiagents.config import ExecutionConfig

    release = threading.Event()

    def results():
        if ends == "timeout":
            release.wait(5)
        while True:
            yield {"error": "timeout"}

    replies = iter([("", [_tool_call("step_a", "call_a"), _tool_call("step_b", "call_b")]), ("Done", [])])
    agent, requests, _ = _agent_with_history(
        monkeypatch, tmp_path, replies, a_results=results(),
        execution=ExecutionConfig(parallel_tool_calls=parallel),
    )
    agent.llm_instance.tool_timeout_ms = 300 if ends == "timeout" else 5000
    try:
        if entry == "achat":
            await agent.achat("Read A and B", stream=False)
        elif entry == "chat":
            agent.chat("Read A and B", stream=False)
        else:
            _collect(agent.iter_stream("Read A and B"))
    finally:
        release.set()

    # The model is told in this turn; only a tool's own answer is kept for later ones.
    assert [m["tool_call_id"] for m in requests[1] if m["role"] == "tool"] == ["call_a", "call_b"]
    stored = agent._session_store.get_chat_history("tool-history")
    kept = ["call_a", "call_b"] if ends == "own-payload" else None
    for messages in (agent.chat_history, stored):
        ids = [m["tool_call_id"] for m in messages if m["role"] == "tool"]
        assert ids == kept if kept else len(ids) == 1
        assert [c["id"] for m in messages for c in m.get("tool_calls") or []] == ids


@pytest.mark.parametrize("mode", ["agentic", "propose"])
def test_learning_still_receives_user_and_final_answer(monkeypatch, tmp_path, mode):
    from types import SimpleNamespace

    replies = iter([("", [_tool_call("step_a", "call_a")]), ("Done", [])])
    agent, _, _ = _agent_with_history(monkeypatch, tmp_path, replies, learn=mode)
    received = []

    def record(messages, **kwargs):
        received.extend((msg["role"], msg["content"]) for msg in messages)

    agent._memory_instance = SimpleNamespace(learn=SimpleNamespace(process_conversation=record))
    assert agent.chat("Read A", stream=False) == "Done"
    assert received == [("user", "Read A"), ("assistant", "Done")]


def test_durable_stream_fallback_keeps_executor_behavior(monkeypatch, tmp_path):
    from praisonaiagents.config import ExecutionConfig

    replies = iter([
        ("", [_tool_call("step_a", "call_0")]),
        ("", [_tool_call("step_b", "call_0")]),
        ("Done", []),
    ])
    agent, requests, executed = _agent_with_history(
        monkeypatch, tmp_path, replies,
        execution=ExecutionConfig(durable=True, journal_path=str(tmp_path / "journal.db")),
    )
    monkeypatch.setattr(agent.llm_instance, "_supports_streaming_tools", lambda: False)
    assert _collect(agent.iter_stream("Read both fixtures")) == "Done"
    assert executed == ["a", "b"]
    assert [m["content"] for m in requests[-1] if m["role"] == "tool"] == ["7", "11"]
    assert [m["role"] for m in agent.chat_history] == ["user", "assistant"]


def test_stream_fallback_keeps_valid_sibling_of_malformed_call(monkeypatch, tmp_path):
    invalid = _tool_call("step_a", "call_a")
    invalid["function"]["arguments"] = '{"cut":'
    replies = iter([("", [invalid, _tool_call("step_b", "call_b")]), ("Done", [])])
    agent, requests, executed = _agent_with_history(monkeypatch, tmp_path, replies)
    monkeypatch.setattr(agent.llm_instance, "_supports_streaming_tools", lambda: False)

    assert _collect(agent.start("Read both fixtures", stream=True)) == "Done"
    assert executed == ["b"]
    assert [m["tool_call_id"] for m in requests[-1] if m["role"] == "tool"] == ["call_a", "call_b"]
    stored = agent._session_store.get_chat_history("tool-history")
    assert [c["id"] for m in stored for c in m.get("tool_calls") or []] == ["call_b"]
    assert [m["tool_call_id"] for m in stored if m["role"] == "tool"] == ["call_b"]


@pytest.mark.asyncio
async def test_after_llm_hook_keeps_its_own_tool_history(monkeypatch, tmp_path):
    from praisonaiagents.hooks import HookEvent, HookRegistry, HookResult

    replies = iter([("", [_tool_call("step_b", "nested")]), ("1", [])])
    nested, _, executed = _agent_with_history(monkeypatch, tmp_path, replies)
    registry = HookRegistry()

    async def after_llm(data):
        await nested.llm_instance.get_response_async(
            prompt="Read B", tools=nested.tools, execute_tool_fn=nested.execute_tool_async,
            stream=False, verbose=False,
        )
        return HookResult.allow()

    registry.register_function(HookEvent.AFTER_LLM, after_llm)
    agent, _, _ = _agent_with_history(monkeypatch, tmp_path, iter([("1", [])]), hooks=registry)
    assert await agent.achat("Count", stream=False) == "1"
    assert executed == ["b"]
    stored = agent._session_store.get_chat_history("tool-history")
    assert [m["role"] for m in stored] == ["user", "assistant"]


@pytest.mark.asyncio
@pytest.mark.parametrize("as_async", [False, True], ids=["chat", "achat"])
async def test_transient_recovery_keeps_the_recovered_tool_exchange(monkeypatch, tmp_path, as_async):
    from praisonaiagents.agent.retry_utils import RetryBackoffConfig

    replies = iter([("", [_tool_call("step_a", "call_a")]), ("Done", [])])
    agent, _, executed = _agent_with_history(
        monkeypatch, tmp_path, replies,
        retry=RetryBackoffConfig(max_retries=0, base_delay=0.001, max_delay=0.001, recovery_cycles=1, recovery_backoff=(0.001,)),
    )
    name = "_acompletion_with_retry" if as_async else "_completion_with_retry"
    answer, failures = getattr(agent.llm_instance, name), [ConnectionError("Connection error. timed out")]

    def fail_once(**kwargs):
        if failures:
            raise failures.pop()
        return answer(**kwargs)

    monkeypatch.setattr(agent.llm_instance, name, fail_once)
    ask = agent.achat("Read A", stream=False) if as_async else agent.chat("Read A", stream=False)
    assert (await ask if as_async else ask) == "Done"
    assert not failures and executed == ["a"]
    assert [m["role"] for m in agent.chat_history] == ["user", "assistant", "tool", "assistant"]


def test_empty_stream_after_a_tool_leaves_no_unanswered_prompt(monkeypatch, tmp_path):
    replies = iter([("", [_tool_call("step_a", "call_a")]), ("", [])])
    agent, _, executed = _agent_with_history(monkeypatch, tmp_path, replies)
    assert _collect(agent.iter_stream("Read A")) == ""
    assert executed == ["a"]
    assert agent.chat_history == []


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["chat", "achat", "iter_stream"])
@pytest.mark.parametrize(("model", "thinking", "resent"), [
    ("anthropic/claude-sonnet-4-5", {"reasoning_effort": "medium"}, False),
    ("bedrock/us.anthropic.claude-3-7-sonnet-20250219-v1:0", {"reasoning_effort": "low"}, False),
    ("anthropic/claude-sonnet-4-5", {}, True),
    ("anthropic/claude-opus-4-7", {"reasoning_effort": "medium"}, True),
    ("anthropic/claude-sonnet-5-6", {"reasoning_effort": "medium"}, True),
])
async def test_past_tool_calls_do_not_turn_a_thinking_budget_off(
    monkeypatch, tmp_path, entry, model, thinking, resent,
):
    """LiteLLM drops the budget from a request whose last tool call has no thinking block."""
    from litellm.utils import last_assistant_with_tool_calls_has_no_thinking_blocks

    replies = iter([("", [_tool_call("step_a", "call_a")]), ("Done", []), ("Again", [])])
    agent, requests, _ = _agent_with_history(monkeypatch, tmp_path, replies, model=model, **thinking)
    for prompt in ("Read A", "And now?"):
        if entry == "iter_stream":
            _collect(agent.iter_stream(prompt))
        elif entry == "achat":
            await agent.achat(prompt, stream=False)
        else:
            agent.chat(prompt, stream=False)

    assert len(requests) == 3
    assert last_assistant_with_tool_calls_has_no_thinking_blocks(requests[2]) is resent
    assert [m["role"] for m in requests[2] if m["role"] != "system"] == (
        ["user", "assistant", "tool", "assistant", "user"] if resent else ["user", "assistant", "user"])
    assert [m["role"] for m in agent._session_store.get_chat_history("tool-history")][:4] == [
        "user", "assistant", "tool", "assistant"]


@pytest.mark.asyncio
@pytest.mark.parametrize("as_async", [False, True], ids=["chat", "achat"])
async def test_guardrail_retry_with_a_thinking_budget_sees_its_own_tool_results(monkeypatch, tmp_path, as_async):
    """The retry rewrites the answer from this turn's results; earlier turns stay out."""
    from praisonaiagents.config import GuardrailConfig

    def validate(output):
        return (False, "Revise") if "rejected" in output.raw else (True, output)

    replies = iter([
        ("", [_tool_call("step_a", "call_a")]), ("Done", []),
        ("", [_tool_call("step_b", "call_b")]), ("rejected", []),
        ("", [_tool_call("step_a", "call_c")]), ("rejected again", []), ("Approved", []), ("Bye", []),
    ])
    agent, requests, executed = _agent_with_history(
        monkeypatch, tmp_path, replies, model="anthropic/claude-sonnet-4-5", reasoning_effort="medium",
        guardrails=GuardrailConfig(validator=validate, max_retries=2),
    )
    monkeypatch.setattr(agent, "_guardrail_retry_delay", lambda attempt: 0)
    answers = []
    for prompt in ("Read A", "Read B", "And now?"):
        answers.append(await agent.achat(prompt, stream=False) if as_async else agent.chat(prompt, stream=False))

    assert answers == ["Done", "Approved", "Bye"]
    assert executed == ["a", "b", "a"]
    for number, ids in ((2, []), (4, ["call_b"]), (6, ["call_b", "call_c"]), (7, [])):
        assert [c["id"] for m in requests[number] for c in m.get("tool_calls") or []] == ids
        assert [m["tool_call_id"] for m in requests[number] if m["role"] == "tool"] == ids
    assert [m["content"] for m in requests[4] if m["role"] == "tool"] == ["11"]


def test_cache_breakpoint_skips_a_stored_tool_call(monkeypatch, tmp_path):
    from praisonaiagents.config import CachingConfig

    replies = iter([("", [_tool_call("step_a", "call_a")]), ("Done", []), ("Again", [])])
    agent, requests, _ = _agent_with_history(
        monkeypatch, tmp_path, replies, model="anthropic/claude-sonnet-4-5",
        caching=CachingConfig(prompt_caching=True),
    )
    agent.chat("Read A", stream=False)
    agent.chat("And now?", stream=False)
    marked = [m for m in requests[2] if m["role"] != "system" and "cache_control" in str(m["content"])]
    assert [(m["role"], m["content"][0]["text"]) for m in marked] == [("user", "Read A")]
