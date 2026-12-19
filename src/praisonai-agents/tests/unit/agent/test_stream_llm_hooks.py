"""LLM hook parity for streamed turns (#7479 gap 1).

``start(stream=True)`` / ``iter_stream()`` must fire the same
``BEFORE_LLM`` / ``BEFORE_TOOL_DEFINITIONS`` / ``AFTER_LLM`` hooks as the
non-streaming path, including their message rewrites, tool-definition filters
and blocking behaviour.  Everything runs against an in-process fake client.
"""

import types

import pytest

from praisonaiagents import Agent
from praisonaiagents.hooks import HookEvent, HookResult
from praisonaiagents.llm.llm import LLM


class _Delta:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


class _Choice:
    def __init__(self, delta):
        self.delta = delta


class _Chunk:
    def __init__(self, content=None, tool_calls=None):
        self.choices = [_Choice(_Delta(content, tool_calls))]
        self.usage = None


class _UsageChunk:
    def __init__(self, prompt_tokens, completion_tokens):
        self.choices = []
        self.usage = types.SimpleNamespace(
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
        )


class _ToolChunk:
    def __init__(self, call_id, name, arguments, index=0):
        delta = _Delta(
            None,
            [types.SimpleNamespace(
                index=index,
                id=call_id,
                function=types.SimpleNamespace(name=name, arguments=arguments),
            )],
        )
        self.choices = [_Choice(delta)]
        self.usage = None


class _Completions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self.responses:
            raise AssertionError("unexpected extra LLM request")
        return iter(self.responses.pop(0))


class _Chat:
    def __init__(self, completions):
        self.completions = completions


class _SyncClient:
    def __init__(self, completions):
        self.chat = _Chat(completions)


class _FakeOpenAIClient:
    def __init__(self, responses):
        self.completions = _Completions(responses)
        self.sync_client = _SyncClient(self.completions)

    def build_messages(self, prompt, system_prompt=None, chat_history=None,
                       output_json=None, output_pydantic=None):
        messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
        messages.extend(chat_history or [])
        messages.append({"role": "user", "content": str(prompt)})
        return messages, str(prompt)


def _agent(tmp_path, monkeypatch, responses, tools=None, execution=None):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    agent = Agent(name="s", instructions="x", llm="gpt-4o-mini", tools=tools, execution=execution)
    agent._using_custom_llm = False
    client = _FakeOpenAIClient(responses)
    agent._Agent__openai_client = client
    return agent, client


def _record(agent, event, sink):
    def hook(data):
        sink.append(data)
        return HookResult.allow()

    return agent._hook_runner.registry.register_function(event, hook)


def _text_response(*chunks, usage=None):
    response = [_Chunk(c) for c in chunks]
    if usage is not None:
        response.append(_UsageChunk(*usage))
    return response


@pytest.mark.parametrize("run", [
    lambda agent: agent.iter_stream("hi"),
    lambda agent: agent.start("hi", stream=True),
], ids=["iter_stream", "start_stream"])
def test_streamed_turn_fires_before_and_after_llm_once(tmp_path, monkeypatch, run):
    agent, client = _agent(tmp_path, monkeypatch, [_text_response("hello", usage=(3, 4))])
    monkeypatch.setattr("time.perf_counter", lambda: 1000.0)
    seen = []
    before_id = _record(agent, HookEvent.BEFORE_LLM, seen)
    after_id = _record(agent, HookEvent.AFTER_LLM, seen)
    try:
        assert "".join(run(agent)) == "hello"
    finally:
        agent._hook_runner.registry.unregister(before_id)
        agent._hook_runner.registry.unregister(after_id)

    assert [item.event_name for item in seen] == [HookEvent.BEFORE_LLM, HookEvent.AFTER_LLM]
    before, after = seen
    assert before.messages[-1] == {"role": "user", "content": "hi"}
    assert after.messages is before.messages or after.messages == before.messages
    assert after.response == "hello"
    assert after.tokens_used == 7
    assert after.latency_ms == 0
    assert len(client.completions.calls) == 1


def test_default_stream_chunks_keep_order_without_hooks(tmp_path, monkeypatch):
    agent, client = _agent(tmp_path, monkeypatch, [_text_response("ORANGE-", "PANDA")])
    assert list(agent.iter_stream("hi")) == ["ORANGE-", "PANDA"]
    assert len(client.completions.calls) == 1


@pytest.mark.parametrize("after_tool", [False, True])
def test_closing_native_stream_releases_provider(tmp_path, monkeypatch, after_tool):
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    agent, client = _agent(tmp_path, monkeypatch, [], tools=[add] if after_tool else None)
    closed = []

    class ProviderStream:
        def __iter__(self):
            return iter(_text_response("first", "second"))

        def close(self):
            closed.append(True)

    streams = iter(
        [iter([_ToolChunk("call_1", "add", '{"a": 2, "b": 3}')]), ProviderStream()]
        if after_tool else [ProviderStream()]
    )
    monkeypatch.setattr(client.completions, "create", lambda **kwargs: next(streams))
    seen = []
    hook_id = _record(agent, HookEvent.AFTER_LLM, seen)
    try:
        stream = agent.iter_stream("hi")
        assert next(stream) == "first"
        stream.close()
    finally:
        agent._hook_runner.registry.unregister(hook_id)

    assert closed == [True]
    assert [item.response for item in seen] == ([""] if after_tool else [])


def test_before_llm_rewrite_reaches_streamed_request(tmp_path, monkeypatch):
    agent, client = _agent(tmp_path, monkeypatch, [_text_response("ok")])
    registry = agent._hook_runner.registry

    def redact(data):
        messages = [
            {**message, "content": str(message.get("content", "")).replace("my secret", "[redacted]")}
            for message in data.messages
        ]
        return HookResult(decision="allow", modified_input={"messages": messages})

    hook_id = registry.register_function(HookEvent.BEFORE_LLM, redact, sequential=True)
    try:
        assert "".join(agent.iter_stream("my secret")) == "ok"
    finally:
        registry.unregister(hook_id)

    sent = client.completions.calls[0]["messages"]
    assert all("my secret" not in str(message.get("content", "")) for message in sent)
    assert any(message.get("content") == "[redacted]" for message in sent)


def test_blocking_before_llm_skips_streamed_request(tmp_path, monkeypatch):
    agent, client = _agent(tmp_path, monkeypatch, [_text_response("never")])
    agent.verbose = True
    registry = agent._hook_runner.registry
    hook_id = registry.register_function(
        HookEvent.BEFORE_LLM, lambda data: HookResult.deny("policy")
    )
    try:
        assert list(agent.iter_stream("hi")) == []
    finally:
        registry.unregister(hook_id)

    assert client.completions.calls == []
    assert agent.last_stop_reason == "error"
    assert agent.verbose is True


def test_before_tool_definitions_shapes_streamed_request(tmp_path, monkeypatch):
    def read_file(path: str) -> str:
        """Read a file."""
        return path

    def delete_file(path: str) -> str:
        """Delete a file."""
        return path

    agent, client = _agent(
        tmp_path, monkeypatch, [_text_response("ok")], tools=[read_file, delete_file]
    )
    registry = agent._hook_runner.registry
    seen = []
    hook_id = _record(agent, HookEvent.BEFORE_TOOL_DEFINITIONS, seen)

    def drop_delete(data):
        data.tool_definitions[:] = [
            tool for tool in data.tool_definitions
            if tool["function"]["name"] != "delete_file"
        ]
        return HookResult.allow()

    drop_id = registry.register_function(HookEvent.BEFORE_TOOL_DEFINITIONS, drop_delete)
    try:
        assert "".join(agent.iter_stream("hi")) == "ok"
    finally:
        registry.unregister(hook_id)
        registry.unregister(drop_id)

    assert len(seen) == 1
    names = [tool["function"]["name"] for tool in client.completions.calls[0]["tools"]]
    assert names == ["read_file"]


def test_streamed_tool_round_fires_llm_hooks_for_each_request(tmp_path, monkeypatch):
    calls = []

    def add(a: int, b: int) -> int:
        """Add two numbers."""
        calls.append((a, b))
        return a + b

    first = [_ToolChunk("call_1", "add", '{"a": 2, "b": 3}')]
    second = _text_response("done")
    agent, client = _agent(tmp_path, monkeypatch, [first, second], tools=[add])
    before, after = [], []
    before_id = _record(agent, HookEvent.BEFORE_LLM, before)
    after_id = _record(agent, HookEvent.AFTER_LLM, after)
    try:
        assert "".join(agent.iter_stream("go")) == "done"
    finally:
        agent._hook_runner.registry.unregister(before_id)
        agent._hook_runner.registry.unregister(after_id)

    assert calls == [(2, 3)]
    assert len(client.completions.calls) == 2
    assert [item.event_name for item in before] == [HookEvent.BEFORE_LLM, HookEvent.BEFORE_LLM]
    assert [item.response for item in after] == ["", "done"]
    assert [item.tokens_used for item in after] == [0, 0]


def test_custom_llm_stream_fires_before_and_after_llm(tmp_path, monkeypatch):
    captured = {}

    class _CustomLLM:
        model = "fake/model"

        def get_response_stream(self, **kwargs):
            captured.update(kwargs)
            yield "he"
            yield "llo"

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    agent = Agent(name="s", instructions="x", llm="gpt-4o-mini")
    agent._using_custom_llm = True
    agent.llm_instance = _CustomLLM()

    seen = []
    before_id = _record(agent, HookEvent.BEFORE_LLM, seen)
    after_id = _record(agent, HookEvent.AFTER_LLM, seen)
    try:
        assert "".join(agent.iter_stream("hi")) == "hello"
    finally:
        agent._hook_runner.registry.unregister(before_id)
        agent._hook_runner.registry.unregister(after_id)

    assert [item.event_name for item in seen] == [HookEvent.BEFORE_LLM, HookEvent.AFTER_LLM]
    assert seen[0].messages[-1] == {"role": "user", "content": "hi"}
    assert seen[1].response == "hello"
    assert captured["prompt"] == "hi"


def test_custom_llm_stream_applies_tool_definition_hook(tmp_path, monkeypatch):
    calls = []

    def lookup_order(order_id: str) -> str:
        """Get an order."""
        return order_id

    def lookup_customer(customer_id: str) -> str:
        """Get a customer."""
        return customer_id

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    agent = Agent(
        name="s", instructions="x", llm="gpt-4o-mini",
        tools=[lookup_order, lookup_customer], output="silent",
    )
    client = LLM(model="anthropic/claude-sonnet-4-20250514")
    monkeypatch.setattr(agent, "_using_custom_llm", True)
    monkeypatch.setattr(agent, "llm_instance", client)

    def complete(**kwargs):
        calls.append(kwargs)
        message = types.SimpleNamespace(content="ok", tool_calls=None)
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=message, finish_reason="stop")],
        )

    monkeypatch.setattr(client, "_completion_with_retry", complete)
    registry = agent._hook_runner.registry
    observed = []

    def filter_tools(data):
        observed.extend(data.tool_definitions)
        data.tool_definitions[:] = [
            tool for tool in data.tool_definitions
            if tool["function"]["name"] == "lookup_order"
        ]
        return HookResult.allow()

    hook_id = registry.register_function(HookEvent.BEFORE_TOOL_DEFINITIONS, filter_tools)
    try:
        assert "".join(agent.iter_stream("hi")) == "ok"
    finally:
        registry.unregister(hook_id)

    assert [tool["function"]["name"] for tool in observed] == ["lookup_order", "lookup_customer"]
    sent, = calls
    tool, = sent["tools"]
    assert tool["function"]["name"] == "lookup_order"
    assert tool["function"]["parameters"]["properties"]["order_id"]["type"] == "string"


def test_denied_custom_stream_never_persists_a_user_turn(tmp_path, monkeypatch):
    agent, _ = _agent(tmp_path, monkeypatch, [])
    agent._using_custom_llm = True
    stored = []
    monkeypatch.setattr(agent, "_persist_message", lambda *args: stored.append(args))

    def unexpected_request(**kwargs):
        pytest.fail("The model was called despite the hook denial")

    agent.llm_instance = types.SimpleNamespace(
        model="fake/model", get_response_stream=unexpected_request,
    )
    registry = agent._hook_runner.registry
    hook_id = registry.register_function(HookEvent.BEFORE_LLM, lambda _: HookResult.deny("denied"))
    try:
        assert list(agent.iter_stream("hello")) == []
    finally:
        registry.unregister(hook_id)

    assert agent.chat_history == []
    assert stored == []


@pytest.mark.parametrize("after_tool", [False, True])
def test_budget_stop_reports_completed_stream_to_after_llm(tmp_path, monkeypatch, after_tool):
    from praisonaiagents.errors import BudgetExceededError

    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    completed_response = _text_response("done", usage=(2, 3))
    responses = [[_ToolChunk("call_1", "add", '{"a": 2, "b": 3}')], completed_response] if after_tool else [completed_response]
    agent, _ = _agent(tmp_path, monkeypatch, responses, tools=[add] if after_tool else None)
    agent._max_budget = 1
    agent._on_budget_exceeded = "stop"
    monkeypatch.setattr(agent, "_calculate_llm_cost", lambda *a, **kw: 1)
    seen = []
    hook_id = _record(agent, HookEvent.AFTER_LLM, seen)
    try:
        with pytest.raises(BudgetExceededError):
            list(agent.iter_stream("go"))
    finally:
        agent._hook_runner.registry.unregister(hook_id)

    assert [item.response for item in seen] == (["", "done"] if after_tool else ["done"])
    assert seen[-1].tokens_used == 5


def test_custom_stream_budgets_and_sends_the_hook_accepted_prompt(tmp_path, monkeypatch):
    agent, _ = _agent(tmp_path, monkeypatch, [])
    agent._using_custom_llm = True
    observed = []
    sent = []

    def stream(**kwargs):
        sent.append(kwargs)
        yield "ok"

    def compact(messages, **kwargs):
        observed.append([message["content"] for message in messages])
        return [{"role": "user", "content": "short accepted prompt"}], {}

    agent.llm_instance = types.SimpleNamespace(model="fake/model", get_response_stream=stream)
    monkeypatch.setattr(agent, "_apply_context_management", compact)
    monkeypatch.setattr(agent, "context_manager", object())

    def rewrite(data):
        data.messages[-1] = {"role": "user", "content": "accepted prompt"}
        return HookResult.allow()

    registry = agent._hook_runner.registry
    hook_id = registry.register_function(HookEvent.BEFORE_LLM, rewrite, sequential=True)
    try:
        assert "".join(agent.iter_stream("original prompt")) == "ok"
    finally:
        registry.unregister(hook_id)

    assert observed == [["accepted prompt"]]
    assert sent[0]["prompt"] == "short accepted prompt"
    assert sent[0]["chat_history"] == []


@pytest.mark.parametrize("source", ["native", "custom", "followup"])
def test_guard_stops_before_the_bad_delta_and_fires_on_error_once(tmp_path, monkeypatch, source):
    from praisonaiagents.agent.run_outcome import RunOutcome
    from praisonaiagents.errors import LLMError

    def add(a: int, b: int) -> int:
        return a + b

    reads, closed, errors = [], [], []

    def stream():
        try:
            for part in ("ok", " \t", "\n ", "unread"):
                reads.append(part)
                yield part if source == "custom" else _Chunk(part)
        finally:
            closed.append(True)

    responses = [stream()]
    if source == "followup":
        responses.insert(0, [_ToolChunk("call_1", "add", '{"a": 2, "b": 3}')])
    agent, client = _agent(
        tmp_path, monkeypatch, responses, tools=[add] if source == "followup" else None,
        execution={"output_guard": {"max_whitespace_run": 3}},
    )
    if source == "custom":
        agent._using_custom_llm = True
        agent.llm_instance = types.SimpleNamespace(model="fake/model", get_response_stream=lambda **kw: responses[0])

    handle = _record(agent, HookEvent.ON_ERROR, errors)
    try:
        chunks = agent.iter_stream("hi")
        assert next(chunks) == "ok"
        assert next(chunks) == " \t"
        with pytest.raises(LLMError, match="whitespace") as exc:
            next(chunks)
        assert reads == ["ok", " \t", "\n "]
        assert closed == [True]
        assert agent.last_stop_reason == "error"
        assert agent._last_error is exc.value
        assert RunOutcome.from_exception(exc.value).reason == "failed"
        assert [event.error_type for event in errors] == ["OutputDegenerateError"]
        assert not exc.value.is_retryable
    finally:
        agent._hook_runner.registry.unregister(handle)


def test_first_delta_repetition_does_not_fall_back_or_poison_next_turn(tmp_path, monkeypatch):
    from praisonaiagents.errors import LLMError

    agent, client = _agent(
        tmp_path, monkeypatch, [_text_response("prefix abcabcabc suffix"), _text_response("abcabc")],
        execution={"output_guard": {"repeat_threshold": 3, "repeat_window_chars": 9}},
    )
    with pytest.raises(LLMError, match="repet"):
        next(agent.start("first", stream=True))
    assert len(client.completions.calls) == 1
    assert "".join(agent.iter_stream("second")) == "abcabc"
    assert agent.last_stop_reason == "completed"


def test_stream_guard_is_opt_in(tmp_path, monkeypatch):
    agent, _ = _agent(tmp_path, monkeypatch, [_text_response(" " * 2000, "abc" * 50)])
    assert "".join(agent.iter_stream("hi")) == " " * 2000 + "abc" * 50
