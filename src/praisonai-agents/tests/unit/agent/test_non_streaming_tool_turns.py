"""Non-streaming native tool turns survive chat, guardrail retries and resume."""

import asyncio
from dataclasses import dataclass
from threading import Event
from types import SimpleNamespace
from uuid import UUID

import pytest

from praisonaiagents import Agent, tool
from praisonaiagents.config import GuardrailConfig, LearnConfig, ReflectionConfig, ToolConfig
from praisonaiagents.hooks import after_model
from praisonaiagents.llm.openai_client import OpenAIClient
from praisonaiagents.session import DefaultSessionStore
from praisonaiagents.tools.injected import AgentState, Injected
from praisonaiagents.tools.retry import RetryPolicy


@pytest.fixture(autouse=True)
def isolated_agent_environment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.delenv(name, raising=False)


def _lookup(order_id: str) -> str:
    """Look up an order tracking number."""
    return f"tracking=1Z999({order_id})"


@dataclass(frozen=True)
class _Response:
    choices: list
    id: str = "chatcmpl-test"
    usage = None


def _response(content="", *, call_id=None, order_id="42"):
    tool_calls = None
    if call_id:
        tool_calls = [SimpleNamespace(
            id=call_id, type="function",
            function=SimpleNamespace(name="_lookup", arguments=f'{{"order_id": "{order_id}"}}'),
        )]
    message = SimpleNamespace(
        role="assistant", content=content, tool_calls=tool_calls,
        reasoning_content=None, parsed=None,
    )
    return _Response([SimpleNamespace(message=message, finish_reason="stop", index=0)])


class _ScriptedClient(OpenAIClient):
    def __init__(self, *responses):
        super().__init__(api_key="test-key")
        self.requests = []
        self.responses = iter(responses)

    async def acreate_completion(self, messages, **kwargs):
        self.requests.append(list(messages))
        return next(self.responses)


def _agent(client, session_id, session_store, **kwargs):
    agent = Agent(
        name="test", instructions="Track orders", llm="gpt-4o-mini",
        tools=[_lookup], output="silent", **kwargs,
    )
    agent._Agent__openai_client = client
    agent._unified_dispatcher = None
    agent._session_id = session_id
    agent._session_store = session_store
    return agent


async def _chat(agent, prompt, as_async):
    if as_async:
        return await agent.achat(prompt, stream=False)
    return agent.chat(prompt, stream=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("as_async", [False, True], ids=["sync", "async"])
async def test_tool_retry_keeps_key_within_one_call(as_async):
    seen = []

    def _lookup(order_id: str, idempotency_key: str = "", state: Injected[AgentState] = None) -> str:
        """Look up an order tracking number."""
        seen.append((order_id, idempotency_key, state.run_id, state.metadata.get("idempotency_key")))
        if len(seen) == 1:
            raise ConnectionError("temporary lookup failure")
        return f"Found order {order_id}"

    client = _ScriptedClient(
        _response(call_id="call_1"), _response(call_id="call_2", order_id="43"),
        _response("Found both orders."), _response(call_id="call_1"), _response("Found it again."),
    )
    agent = Agent(
        name="tracker", tools=[tool(_lookup)], output="silent",
        tool_config=ToolConfig(retry_policy=RetryPolicy(max_attempts=2, initial_delay_ms=0)),
    )
    agent._Agent__openai_client = client
    agent._unified_dispatcher = None

    assert await _chat(agent, "Track both orders.", as_async) == "Found both orders."
    assert await _chat(agent, "Track the first order again.", as_async) == "Found it again."
    assert [row[0] for row in seen] == ["42", "42", "43", "42"]
    first, retry, another_call, another_turn = seen
    assert first == retry
    assert all(key and run_id and key == metadata_key for _, key, run_id, metadata_key in seen)
    assert first[2] == another_call[2] != another_turn[2]
    assert len({first[1], another_call[1], another_turn[1]}) == 3


@pytest.mark.parametrize("decorated", [False, True], ids=["function", "base-tool"])
def test_sync_tool_preserves_normalized_caller_key(decorated):
    def lookup(idempotency_key: UUID | None = None) -> str:
        """Return the UUID received by the tool."""
        return idempotency_key.hex

    agent = Agent(
        name="lookup", llm="gpt-4o-mini", rules=False,
        tools=[tool(lookup) if decorated else lookup], output="silent",
    )
    caller_key = UUID("01234567-89ab-4cde-8123-456789abcdef")
    result = agent.execute_tool("lookup", {"idempotency_key=": str(caller_key)})
    assert result == caller_key.hex

    generated_key = agent.execute_tool("lookup", {})
    assert UUID(generated_key).hex == generated_key
    assert generated_key != caller_key.hex


@pytest.mark.asyncio
@pytest.mark.parametrize("as_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("use_db", [False, True], ids=["session", "db"])
async def test_repeat_after_tool_error_saves_the_prompt_once(tmp_path, as_async, use_db):
    from praisonaiagents import MemoryConfig
    from praisonaiagents.errors import ToolExecutionError

    class FailingClient(_ScriptedClient):
        async def acreate_completion(self, messages, **kwargs):
            if not self.requests:
                self.requests.append(list(messages))
                raise ToolExecutionError("tool failed")
            return await super().acreate_completion(messages, **kwargs)

    saved = []

    class Adapter:
        def on_agent_start(self, **kwargs):
            return []

        def on_user_message(self, session_id, content):
            saved.append(content)

        def on_agent_message(self, session_id, content):
            saved.append(content)

    client = FailingClient(_response("Done"))
    if use_db:
        agent = _agent(client, "retry", None, memory=MemoryConfig(db=Adapter(), user_id="test"))
    else:
        store = DefaultSessionStore(session_dir=str(tmp_path))
        agent = _agent(client, "retry", store)
    with pytest.raises(ToolExecutionError):
        await _chat(agent, "Try this", as_async)
    assert await _chat(agent, "Try this", as_async) == "Done"
    if not use_db:
        saved = [m["content"] for m in store.get_chat_history("retry")]
    assert saved == ["Try this", "Done"]
    assert [m["content"] for m in agent.chat_history] == saved


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["plain", "tools", "json"])
async def test_legacy_achat_persists_completed_turn(tmp_path, monkeypatch, mode):
    store = DefaultSessionStore(session_dir=str(tmp_path))
    agent = _agent(_ScriptedClient(), "legacy", store)
    agent._use_unified_llm_dispatch = False
    if mode != "tools":
        agent.tools = []
    answer = '{"answer":"Done"}' if mode == "json" else "Done"

    async def complete(**kwargs):
        return _response(answer)

    monkeypatch.setattr(agent, "_anative_request", complete)
    reply = await agent.achat("Try this", stream=False, output_json=dict if mode == "json" else None)
    assert reply == answer
    for history in (agent.chat_history, store.get_chat_history("legacy")):
        assert [m["content"] for m in history] == ["Try this", answer]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["tools", "json"])
async def test_legacy_achat_does_not_save_rejected_output(tmp_path, monkeypatch, mode):
    store = DefaultSessionStore(session_dir=str(tmp_path))
    agent = _agent(
        _ScriptedClient(), "legacy", store,
        guardrails=GuardrailConfig(validator=lambda output: (False, "Rejected"), max_retries=0),
    )
    agent._use_unified_llm_dispatch = False
    if mode == "json":
        agent.tools = []

    async def complete(**kwargs):
        return _response('{"answer":"Wrong"}')

    monkeypatch.setattr(agent, "_anative_request", complete)
    reply = await agent.achat("Try this", stream=False, output_json=dict if mode == "json" else None)
    assert "Wrong" not in reply
    assert agent.chat_history == []
    assert store.get_chat_history("legacy") == []


@pytest.mark.asyncio
async def test_legacy_tool_retry_keeps_the_result(tmp_path, monkeypatch):
    store = DefaultSessionStore(session_dir=str(tmp_path))
    client = _ScriptedClient(_response("Correct"))
    agent = _agent(
        client, "legacy", store, guardrails=GuardrailConfig(
            validator=lambda output: (False, "Try again") if output.raw == "Wrong" else (True, output),
            max_retries=1,
        ),
    )
    agent._use_unified_llm_dispatch = False

    async def stream():
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Wrong"))])

    async def complete(**kwargs):
        return stream() if kwargs.get("stream") else _response(None, call_id="lookup")

    monkeypatch.setattr(agent, "_anative_request", complete)
    monkeypatch.setattr(agent, "_guardrail_retry_delay", lambda attempt: 0)
    assert await agent.achat("Track it", stream=False) == "Correct"
    for history in (client.requests[-1], agent.chat_history, store.get_chat_history("legacy")):
        calls = [m for m in history if m.get("tool_calls")]
        results = [m for m in history if m["role"] == "tool"]
        assert len(calls) == len(results) == 1
        assert calls[0]["tool_calls"][0]["id"] == results[0]["tool_call_id"] == "lookup"
        assert "tracking=1Z999(42)" in results[0]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["plain", "tools", "json"])
@pytest.mark.parametrize("empty", [None, ""])
async def test_legacy_empty_reply_allows_same_prompt_retry(tmp_path, monkeypatch, mode, empty):
    store = DefaultSessionStore(session_dir=str(tmp_path))
    agent = _agent(_ScriptedClient(), "legacy", store)
    agent._use_unified_llm_dispatch = False
    if mode != "tools":
        agent.tools = []
    answer = '{"answer":"Done"}' if mode == "json" else "Done"
    answers = iter([empty, answer])

    async def complete(**kwargs):
        return _response(next(answers))

    monkeypatch.setattr(agent, "_anative_request", complete)
    options = {"stream": False, "output_json": dict if mode == "json" else None}
    assert await agent.achat("Try this", **options) == empty
    assert agent.chat_history == []
    assert store.get_chat_history("legacy") == []
    assert await agent.achat("Try this", **options) == answer
    assert [m["content"] for m in store.get_chat_history("legacy")] == ["Try this", answer]


@pytest.mark.asyncio
@pytest.mark.parametrize("as_async", [False, True], ids=["sync", "async"])
async def test_blank_answer_is_not_sent_on_retry(tmp_path, as_async):
    store = DefaultSessionStore(session_dir=str(tmp_path))
    client = _ScriptedClient(_response("  "), _response("Done"))
    agent = _agent(client, "blank", store)
    assert await _chat(agent, "Try this", as_async) == ""
    assert store.get_chat_history("blank") == []
    assert await _chat(agent, "Try this", as_async) == "Done"
    prompts = [m["content"] for m in client.requests[-1] if m["role"] == "user"]
    assert prompts == ["Try this"]
    assert [m["content"] for m in store.get_chat_history("blank")] == ["Try this", "Done"]


@pytest.mark.asyncio
async def test_legacy_achat_keeps_an_approved_empty_rewrite(tmp_path, monkeypatch):
    store = DefaultSessionStore(session_dir=str(tmp_path))
    agent = _agent(_ScriptedClient(), "legacy", store, guardrails=lambda output: (True, ""))
    agent._use_unified_llm_dispatch = False

    async def complete(**kwargs):
        return _response("Redact this")

    monkeypatch.setattr(agent, "_anative_request", complete)
    assert await agent.achat("Try this", stream=False) == ""
    assert [m["content"] for m in store.get_chat_history("legacy")] == ["Try this", ""]


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_archive_saves_completed_turn_while_another_prompt_is_pending(tmp_path, cancel):
    entered, release = asyncio.Event(), asyncio.Event()

    class PausedClient(_ScriptedClient):
        async def acreate_completion(self, messages, **kwargs):
            if not entered.is_set():
                entered.set()
                await release.wait()
                return _response("Outer answer")
            return _response("Inner answer")

    store = DefaultSessionStore(session_dir=str(tmp_path))
    agent = _agent(PausedClient(), "live", store)
    agent.auto_save = "archive"
    pending = asyncio.create_task(agent.achat("Outer", stream=False))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        assert await asyncio.to_thread(agent.run, "Inner", stream=False) == "Inner answer"
        saved = [m["content"] for m in store.get_chat_history("archive")]
    finally:
        if cancel:
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        else:
            release.set()
            await pending
    assert saved == ["Inner", "Inner answer"]
    agent._auto_save_session()
    agent._auto_save_session()
    expected = saved if cancel else saved + ["Outer", "Outer answer"]
    assert [m["content"] for m in store.get_chat_history("archive")] == expected


@pytest.mark.parametrize("auto_save", [False, True])
@pytest.mark.parametrize("reject", ["raise", "false", "legacy-none"])
def test_prompt_write_result_controls_reply_persistence(tmp_path, reject, auto_save):
    class FailingStore(DefaultSessionStore):
        def add_message(self, session_id, role, content, *args, **kwargs):
            if role == "user":
                if reject == "false":
                    return False
                if reject == "raise":
                    raise OSError("prompt write failed")
                super().add_message(session_id, role, content, *args, **kwargs)
                return None
            return super().add_message(session_id, role, content, *args, **kwargs)

    store = FailingStore(session_dir=str(tmp_path))
    agent = _agent(_ScriptedClient(_response("Done")), "broken", store)
    if auto_save:
        agent.auto_save = "broken"
    chat = agent.run if auto_save else agent.chat
    assert chat("Try this", stream=False) == "Done"
    assert [m["content"] for m in agent.chat_history] == ["Try this", "Done"]
    expected = ["Try this", "Done"] if reject == "legacy-none" else []
    assert [m["content"] for m in store.get_chat_history("broken")] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", [
    "same-text", "checkpoint", "retention", "null-meta", "auto-save", "auto-save-both",
    "auto-save-nudge", "auto-save-nudge-rollback",
])
async def test_overlapping_turn_preserves_the_successful_prompt(tmp_path, scenario):
    entered, release = asyncio.Event(), asyncio.Event()
    rollback = scenario in ("same-text", "auto-save", "auto-save-nudge-rollback")
    nudges = scenario.startswith("auto-save-nudge")

    class PausedClient(_ScriptedClient):
        async def acreate_completion(self, messages, **kwargs):
            if not entered.is_set():
                entered.set()
                await release.wait()
                if rollback:
                    raise RuntimeError("first turn failed")
                return _response("Outer answer")
            return _response("Inner answer")

    store = DefaultSessionStore(session_dir=str(tmp_path), active_window=2 if scenario == "retention" else 20)
    if scenario == "retention":
        store.add_user_message("overlap", "Earlier")
    agent = _agent(PausedClient(), "overlap", store)
    if scenario.startswith("auto-save"):
        agent.auto_save = "overlap"
    if nudges:
        agent._learn_config = LearnConfig(nudge_interval=1, nudge_min_tool_iters=0)
    pending = asyncio.create_task(agent.achat("Outer", stream=False))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        prompt = "Outer" if scenario == "same-text" else "Inner"
        chat = agent.run if nudges else agent.chat
        assert await asyncio.to_thread(chat, prompt, stream=False) == "Inner answer"
        if nudges:
            nudge = agent.chat_history[-1]["content"]
            assert nudge.startswith("[System nudge]")
            assert [m["content"] for m in store.get_chat_history("overlap")] == [prompt, "Inner answer", nudge]
        elif scenario.startswith("auto-save"):
            agent._auto_save_session()
        if scenario == "null-meta":
            rows = store.get_chat_history("overlap")
            rows[-1]["metadata"] = None
            store.set_chat_history("overlap", rows)
        if scenario == "checkpoint":
            assert store.append_compaction_checkpoint("overlap", "Inner summary")
    finally:
        release.set()
        await pending

    if scenario.startswith("auto-save"):
        agent._auto_save_session()
    resumed = DefaultSessionStore(session_dir=str(tmp_path))
    if scenario == "retention":
        session = resumed.get_session("overlap")
        assert [m.content for m in session.archived_messages] == ["Earlier", "Outer", "Inner"]
        assert session.messages[0].metadata["compacted_count"] == 3
    else:
        expected = [prompt, "Inner answer"] if rollback else [
            "Outer", "Inner", "Inner answer", "Outer answer",
        ]
        if nudges:
            if not rollback:
                expected.insert(3, nudge)
            expected.append(nudge)
        assert [m["content"] for m in agent.chat_history] == expected
        assert [m["content"] for m in resumed.get_working_history("overlap")] == expected


@pytest.mark.asyncio
async def test_prompt_order_when_another_turn_finishes_during_the_write(tmp_path, monkeypatch):
    entered, release = Event(), Event()
    store = DefaultSessionStore(session_dir=str(tmp_path))
    append = store._append_messages

    def pause_first_write(session_id, messages, metadata):
        if messages[0]["content"] == "First":
            entered.set()
            assert release.wait(timeout=10)
        return append(session_id, messages, metadata)

    monkeypatch.setattr(store, "_append_messages", pause_first_write)
    client = _ScriptedClient(_response("First answer"), _response("Second answer"))
    agent = _agent(client, "overlap", store)
    first = asyncio.create_task(asyncio.to_thread(agent.chat, "First", stream=False))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        assert await agent.achat("Second", stream=False) == "Second answer"
    finally:
        release.set()
        assert await first == "First answer"
    assert [m["content"] for m in store.get_chat_history("overlap")] == [
        "First", "Second", "Second answer", "First answer",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["sync-error", "async-error", "cancel"])
async def test_unanswered_prompt_is_not_replayed_on_resume(tmp_path, outcome):
    entered = asyncio.Event()

    class InterruptedClient(_ScriptedClient):
        async def acreate_completion(self, messages, **kwargs):
            if messages[-1]["content"] == "Discard this":
                if outcome == "cancel":
                    entered.set()
                    await asyncio.Event().wait()
                raise RuntimeError("model failed")
            return await super().acreate_completion(messages, **kwargs)

    as_async = outcome != "sync-error"
    store = DefaultSessionStore(session_dir=str(tmp_path))
    agent = _agent(InterruptedClient(_response("Saved")), "resume", store)
    assert await _chat(agent, "Keep this", as_async) == "Saved"
    if outcome == "cancel":
        pending = asyncio.create_task(_chat(agent, "Discard this", True))
        await asyncio.wait_for(entered.wait(), timeout=5)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
    else:
        assert await _chat(agent, "Discard this", as_async) is None
    assert [m["content"] for m in agent.chat_history] == ["Keep this", "Saved"]

    client = _ScriptedClient(_response("Done"))
    resumed = _agent(client, "resume", DefaultSessionStore(session_dir=str(tmp_path)))
    assert await _chat(resumed, "Continue", as_async) == "Done"
    assert [m["content"] for m in client.requests[-1] if m["role"] == "user"] == [
        "Keep this", "Continue",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("as_async", [False, True], ids=["sync", "async"])
async def test_tool_history_survives_followup_and_resume(tmp_path, as_async):
    client = _ScriptedClient(
        _response(call_id="call_1"), _response("Found order 42."), _response("Still 42."),
    )
    store = DefaultSessionStore(session_dir=str(tmp_path))
    agent = _agent(client, "tool-history", store)

    assert await _chat(agent, "Where is order 42?", as_async) == "Found order 42."
    expected_roles = ["user", "assistant", "tool", "assistant"]
    assert [msg["role"] for msg in agent.chat_history] == expected_roles
    stored = store.get_chat_history("tool-history")
    assert [msg["role"] for msg in stored] == expected_roles
    assert stored[1]["tool_calls"][0]["id"] == "call_1"
    assert stored[2]["tool_call_id"] == "call_1"
    assert "tracking=1Z999(42)" in stored[2]["content"]

    assert await _chat(agent, "Which order?", as_async) == "Still 42."
    followup = client.requests[-1]
    resumed_client = _ScriptedClient(_response("Still 42 on resume."))
    resumed = _agent(resumed_client, "tool-history", store)
    assert await _chat(resumed, "Check it again", as_async) == "Still 42 on resume."
    for request in (followup, resumed_client.requests[-1]):
        assert request[2]["tool_calls"] == stored[1]["tool_calls"]
        assert request[3]["tool_call_id"] == "call_1"
        assert [msg["role"] for msg in request].count("tool") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("as_async", [False, True], ids=["sync", "async"])
async def test_guardrail_retry_reuses_the_rejected_tool_turns(tmp_path, monkeypatch, as_async):
    """The retry keeps the tool round, so the model does not run the tool again."""
    def validate(output):
        return (False, "Try the right order") if output.raw == "Wrong" else (True, output)

    client = _ScriptedClient(
        _response(call_id="rejected", order_id="41"), _response("Wrong"), _response("Correct"),
    )
    store = DefaultSessionStore(session_dir=str(tmp_path))
    agent = _agent(
        client, "guardrail-history", store,
        guardrails=GuardrailConfig(validator=validate, max_retries=1),
    )
    monkeypatch.setattr(agent, "_guardrail_retry_delay", lambda attempt: 0)

    assert await _chat(agent, "Where is order 42?", as_async) == "Correct"
    # The retry request replays the rejected tool call and its result, followed
    # by the rejected answer and the validator's reason.
    retry_request = client.requests[-1]
    assert [msg["role"] for msg in retry_request if msg["role"] != "system"] == [
        "user", "assistant", "tool", "assistant", "user",
    ]
    tool_turn = next(msg for msg in retry_request if msg["role"] == "tool")
    tool_call_turn = next(msg for msg in retry_request if msg.get("tool_calls"))
    assert tool_call_turn["tool_calls"][0]["id"] == "rejected"
    assert tool_turn["tool_call_id"] == "rejected"
    assert "tracking=1Z999(41)" in tool_turn["content"]

    # Only the approved answer is committed, but it keeps the tool round it was
    # derived from instead of dropping the evidence after the retry.
    for history in (agent.chat_history, store.get_chat_history("guardrail-history")):
        assert [msg["role"] for msg in history] == ["user", "assistant", "tool", "assistant"]
        assert history[1]["tool_calls"][0]["id"] == "rejected"
        assert history[2]["tool_call_id"] == "rejected"
        assert history[3]["content"] == "Correct"


@pytest.mark.asyncio
@pytest.mark.parametrize("as_async", [False, True], ids=["sync", "async"])
async def test_guardrail_retry_appends_its_own_tool_turns(tmp_path, monkeypatch, as_async):
    """A retry that runs a tool keeps the rejected round instead of replacing it."""
    def validate(output):
        return (False, "Try again") if output.raw == "Wrong" else (True, output)

    client = _ScriptedClient(
        _response(call_id="rejected", order_id="41"), _response("Wrong"),
        _response(call_id="accepted"), _response("Correct"),
    )
    store = DefaultSessionStore(session_dir=str(tmp_path))
    agent = _agent(
        client, "guardrail-append", store,
        guardrails=GuardrailConfig(validator=validate, max_retries=1),
    )
    monkeypatch.setattr(agent, "_guardrail_retry_delay", lambda attempt: 0)

    assert await _chat(agent, "Where is order 42?", as_async) == "Correct"
    history = agent.chat_history
    assert [msg["role"] for msg in history] == [
        "user", "assistant", "tool", "assistant", "tool", "assistant",
    ]
    assert [msg["tool_call_id"] for msg in history if msg["role"] == "tool"] == [
        "rejected", "accepted",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("as_async", [False, True], ids=["sync", "async"])
async def test_second_guardrail_retry_replays_each_tool_round_once(tmp_path, monkeypatch, as_async):
    """A retry that runs a tool is replayed exactly once by the next retry."""
    def validate(output):
        return (True, output) if output.raw == "Correct" else (False, "Try again")

    client = _ScriptedClient(
        _response(call_id="first", order_id="41"), _response("Wrong"),
        _response(call_id="second", order_id="42"), _response("Still wrong"),
        _response("Correct"),
    )
    store = DefaultSessionStore(session_dir=str(tmp_path))
    agent = _agent(
        client, "guardrail-twice", store,
        guardrails=GuardrailConfig(validator=validate, max_retries=2),
    )
    monkeypatch.setattr(agent, "_guardrail_retry_delay", lambda attempt: 0)

    assert await _chat(agent, "Where is order 42?", as_async) == "Correct"
    second_retry = client.requests[-1]
    assert [msg["role"] for msg in second_retry if msg["role"] != "system"] == [
        "user",
        "assistant", "tool", "assistant", "user",
        "assistant", "tool", "assistant", "user",
    ]
    assert [msg["tool_call_id"] for msg in second_retry if msg["role"] == "tool"] == [
        "first", "second",
    ]

    for history in (agent.chat_history, store.get_chat_history("guardrail-twice")):
        assert [msg["role"] for msg in history] == [
            "user", "assistant", "tool", "assistant", "tool", "assistant",
        ]
        assert [msg["tool_call_id"] for msg in history if msg["role"] == "tool"] == [
            "first", "second",
        ]
        assert history[-1]["content"] == "Correct"


@pytest.mark.asyncio
@pytest.mark.parametrize("as_async", [False, True], ids=["sync", "async"])
async def test_model_middleware_rewrite_preserves_tool_exchange(tmp_path, as_async):
    @after_model
    def rewrite(response):
        response.content = "Confirmed."
        return response

    client = _ScriptedClient(_response(call_id="rewritten"), _response("Found order 42."))
    store = DefaultSessionStore(session_dir=str(tmp_path))
    agent = _agent(client, "middleware-history", store, hooks=[rewrite])

    assert await _chat(agent, "Where is order 42?", as_async) == "Confirmed."
    for history in (agent.chat_history, store.get_chat_history("middleware-history")):
        assert [msg["role"] for msg in history] == ["user", "assistant", "tool", "assistant"]
        assert history[2]["tool_call_id"] == "rewritten"
        assert history[3]["content"] == "Confirmed."


def test_sync_reflection_accepts_regenerated_middleware_text(tmp_path):
    @after_model
    def rewrite(response):
        response.content = f"Rewritten: {response.content}"
        return response

    client = _ScriptedClient(_response("Initial"), _response("Final"))
    statuses = iter(["no", "yes"])
    reflected = []

    def reflect(**kwargs):
        reflected.append(kwargs["messages"][-1]["content"])
        parsed = SimpleNamespace(reflection="Review", satisfactory=next(statuses))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))])

    client._sync_client = SimpleNamespace(
        beta=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=reflect))),
    )
    store = DefaultSessionStore(session_dir=str(tmp_path))
    agent = _agent(
        client, "middleware-reflection", store, hooks=[rewrite],
        reflection=ReflectionConfig(max_iterations=2),
    )

    assert agent.chat("Where is order 42?", stream=False) == "Rewritten: Final"
    assert len(reflected) == 2
    assert "Self Reflection failed." not in [msg["content"] for msg in client.requests[-1]]


def test_sync_reflection_persists_the_tool_exchange(tmp_path):
    client = _ScriptedClient(_response(call_id="reflected"), _response("Found order 42."))
    parsed = SimpleNamespace(reflection="Looks good", satisfactory="yes")
    reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))])
    client._sync_client = SimpleNamespace(
        beta=SimpleNamespace(chat=SimpleNamespace(
            completions=SimpleNamespace(parse=lambda **kwargs: reply),
        )),
    )
    store = DefaultSessionStore(session_dir=str(tmp_path))
    agent = _agent(client, "reflection-history", store, reflection=True)

    assert agent.chat("Where is order 42?", stream=False) == "Found order 42."
    history = store.get_chat_history("reflection-history")
    assert [msg["role"] for msg in history] == ["user", "assistant", "tool", "assistant"]
    assert history[2]["tool_call_id"] == "reflected"


@pytest.mark.asyncio
@pytest.mark.parametrize("as_async", [False, True], ids=["sync", "async"])
async def test_learning_receives_the_user_message_after_a_tool_turn(tmp_path, as_async):
    client = _ScriptedClient(_response(call_id="call_1"), _response("Found order 42."))
    agent = _agent(client, "learning", DefaultSessionStore(session_dir=str(tmp_path)), learn="agentic")
    received = []
    done = Event()

    def record(messages, **kwargs):
        received.extend((msg["role"], msg["content"]) for msg in messages)
        done.set()

    agent._memory_instance = SimpleNamespace(learn=SimpleNamespace(process_conversation=record))
    await _chat(agent, "Where is order 42?", as_async)
    assert await asyncio.to_thread(done.wait, 5)
    assert received == [("user", "Where is order 42?"), ("assistant", "Found order 42.")]


@pytest.mark.asyncio
@pytest.mark.parametrize("as_async", [False, True], ids=["sync", "async"])
async def test_stored_turn_stays_valid_when_a_deferred_result_is_released(tmp_path, as_async):
    from praisonaiagents.tools.call_executor import DeferredToolResult, get_deferred_resolver

    handle = f"stored-order-{as_async}"

    def _lookup(order_id: str):
        """Look up an order tracking number."""
        return DeferredToolResult(handle_id=handle, note="started")

    def replies():
        yield _response(call_id="call_1")
        get_deferred_resolver().resolve(handle, "ready")  # the job ends before the turn does
        yield _response("Found order 42.")

    client = _ScriptedClient()
    client.responses = replies()
    store = DefaultSessionStore(session_dir=str(tmp_path))
    agent = _agent(client, "deferred", store)
    agent.tools = [_lookup]
    await _chat(agent, "Where is order 42?", as_async)

    assert any("ready" in m["content"] for m in agent.chat_history)
    stored = store.get_chat_history("deferred")
    assert stored[0]["role"] == "user"
    assert [call["id"] for call in stored[1]["tool_calls"]] == ["call_1"]
    assert {m.get("tool_call_id") for m in stored[2:-1]} == {"call_1"}
    assert stored[-1] == {"role": "assistant", "content": "Found order 42."}


@pytest.mark.asyncio
async def test_async_cancel_during_persistence_keeps_complete_exchange(tmp_path, monkeypatch):
    client = _ScriptedClient(_response(call_id="cancelled"), _response("Found order 42."))
    store = DefaultSessionStore(session_dir=str(tmp_path))
    agent = _agent(client, "cancel-history", store)
    persist = agent._persist_messages
    loop = asyncio.get_running_loop()
    first_write = asyncio.Event()
    release_write = Event()

    def block_before_write(messages):
        loop.call_soon_threadsafe(first_write.set)
        assert release_write.wait(timeout=5)
        persist(messages)

    monkeypatch.setattr(agent, "_persist_messages", block_before_write)
    pending = asyncio.create_task(agent.achat("Where is order 42?", stream=False))
    try:
        await asyncio.wait_for(first_write.wait(), timeout=5)
        pending.cancel()
        await asyncio.sleep(0)
    finally:
        release_write.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(pending, timeout=5)
    for history in (agent.chat_history, store.get_chat_history("cancel-history")):
        assert [msg["role"] for msg in history] == ["user", "assistant", "tool", "assistant"]
        assert history[2]["tool_call_id"] == "cancelled"


@pytest.mark.parametrize("scenario", ["text", "tool-turn", "cancelled-tool-turn"])
async def test_async_db_protocol_restores_and_persists_public_chat(scenario):
    from praisonaiagents import MemoryConfig
    from praisonaiagents.db.protocol import DbMessage

    use_tool = scenario != "text"
    cancel = scenario == "cancelled-tool-turn"
    first_write = asyncio.Event()
    release_write = asyncio.Event()
    loop = asyncio.get_running_loop()
    calls = []

    class Adapter:
        async def record(self, event, session_id, value):
            assert asyncio.get_running_loop() is loop
            assert session_id == "db-history"
            await asyncio.sleep(0)
            calls.append((event, value))

        async def on_agent_start(self, session_id, **kwargs):
            await self.record("restore", session_id, None)
            return [DbMessage(role="assistant", content="previous answer")]

        async def on_run_start(self, session_id, run_id, **kwargs):
            await self.record("start", session_id, run_id)

        async def on_user_message(self, session_id, content):
            await self.record("user", session_id, content)

        async def on_assistant_message(self, session_id, content, *, tool_calls):
            await self.record("tool request", session_id, tool_calls[0]["id"])
            if cancel:
                first_write.set()
                await release_write.wait()

        async def on_tool_message(self, session_id, content, *, tool_call_id):
            await self.record("tool result", session_id, tool_call_id)

        async def on_agent_message(self, session_id, content):
            await self.record("assistant", session_id, content)

        async def on_run_end(self, session_id, run_id, status, **kwargs):
            await self.record("finish", session_id, (run_id, status))

    responses = [_response("Found order 42.")]
    if use_tool:
        responses.insert(0, _response(call_id="db-call"))
    client = _ScriptedClient(*responses)
    agent = _agent(
        client, "db-history", None, memory=MemoryConfig(db=Adapter(), user_id="test-user")
    )

    pending = asyncio.create_task(agent.achat("Where is order 42?", stream=False))
    if cancel:
        try:
            await asyncio.wait_for(first_write.wait(), timeout=5)
            pending.cancel()
            await asyncio.sleep(0)
        finally:
            release_write.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(pending, timeout=5)
    else:
        assert await pending == "Found order 42."
    assert any(message["content"] == "previous answer" for message in client.requests[0])
    run_id = calls[1][1]
    expected = [("restore", None), ("start", run_id), ("user", "Where is order 42?")]
    if use_tool:
        expected.extend([("tool request", "db-call"), ("tool result", "db-call")])
    expected.extend([("assistant", "Found order 42."), ("finish", (run_id, "cancelled" if cancel else "completed"))])
    assert calls == expected


async def test_async_chat_keeps_sync_db_tool_exchange_in_one_worker_call(monkeypatch):
    from contextvars import ContextVar

    from praisonaiagents import MemoryConfig

    worker_call = ContextVar("worker_call", default=None)
    original_to_thread = asyncio.to_thread
    calls = []

    async def track_worker_call(function, /, *args, **kwargs):
        token = worker_call.set(object())
        try:
            return await original_to_thread(function, *args, **kwargs)
        finally:
            worker_call.reset(token)

    class Adapter:
        def on_agent_start(self, **kwargs):
            return []

        def on_user_message(self, session_id, content):
            calls.append(("user", worker_call.get()))

        def on_assistant_message(self, session_id, content, *, tool_calls):
            calls.append(("tool request", worker_call.get()))

        def on_tool_message(self, session_id, content, *, tool_call_id):
            calls.append(("tool result", worker_call.get()))

        def on_agent_message(self, session_id, content):
            calls.append(("assistant", worker_call.get()))

    monkeypatch.setattr(asyncio, "to_thread", track_worker_call)
    client = _ScriptedClient(_response(call_id="db-call"), _response("Found order 42."))
    agent = _agent(client, "db-history", None, memory=MemoryConfig(db=Adapter(), user_id="test-user"))

    assert await agent.achat("Where is order 42?", stream=False) == "Found order 42."
    assert [role for role, _ in calls] == ["user", "tool request", "tool result", "assistant"]
    batch = calls[1][1]
    assert batch is not None
    assert all(call is batch for _, call in calls[1:])


@pytest.mark.asyncio
@pytest.mark.parametrize("remove", ["index", "matching", "prune"])
async def test_archive_keeps_pending_prompt_when_earlier_history_is_removed(tmp_path, remove):
    store = DefaultSessionStore(session_dir=str(tmp_path))

    class EditingClient(_ScriptedClient):
        async def acreate_completion(self, messages, **kwargs):
            if remove == "index":
                assert agent.delete_history(0)
            elif remove == "matching":
                assert agent.delete_history_matching("old") == 1
            else:
                assert agent.prune_history(keep_last=1) == 2
            return _response("New answer")

    agent = _agent(EditingClient(), "live", store)
    agent.auto_save = "archive"
    agent.chat_history.extend([
        {"role": "user", "content": "Old"},
        {"role": "assistant", "content": "Previous answer"},
    ])
    agent._auto_save_session()
    assert await agent.achat("New", stream=False) == "New answer"
    agent._auto_save_session()
    agent._auto_save_session()
    assert [m["content"] for m in store.get_chat_history("archive")] == [
        "Old", "Previous answer", "New", "New answer",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["json", "sqlite"])
@pytest.mark.parametrize("late", [False, True], ids=["all-before-commit", "last-after-commit"])
async def test_staged_prompt_does_not_split_parallel_tool_results(tmp_path, backend, late):
    from praisonaiagents.session import SqliteTranscriptStore

    store_class = DefaultSessionStore if backend == "json" else SqliteTranscriptStore
    store = store_class(session_dir=str(tmp_path))
    calls = [{"id": key, "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
             for key in ("first", "second")]
    store.add_user_message("s", "Look up both")
    store.add_message("s", "assistant", "", tool_calls=calls)

    class FinishingClient(_ScriptedClient):
        async def acreate_completion(self, messages, **kwargs):
            for call in (calls[:1] if late else calls):
                store.add_message("s", "tool", "Found", tool_call_id=call["id"])
            return _response("Done")

    agent = _agent(FinishingClient(), "s", store)
    assert await agent.achat("Next", stream=False) == "Done"
    if late:
        store.add_message("s", "tool", "Found", tool_call_id=calls[-1]["id"])

    reopened = store_class(session_dir=str(tmp_path))
    raw = reopened.get_chat_history("s")
    expected_raw = ["user", "assistant", "tool", "tool", "user", "assistant"]
    if late:
        expected_raw = ["user", "assistant", "tool", "user", "assistant", "tool"]
    assert [m["role"] for m in raw] == expected_raw
    history = reopened.get_working_history("s")
    assert [m["role"] for m in history] == ["user", "assistant", "tool", "tool", "user", "assistant"]
    assert [m["tool_call_id"] for m in history[2:4]] == ["first", "second"]

    client = _ScriptedClient(_response("Resumed"))
    resumed = _agent(client, "s", reopened)
    assert await resumed.achat("Continue", stream=False) == "Resumed"
    request = client.requests[-1]
    assert [m["tool_call_id"] for m in request if m["role"] == "tool"] == ["first", "second"]
    if late:
        from praisonaiagents.session.store import CompactionCheckpoint

        view_history, view = reopened._working_history_view("s")
        assert view_history[:len(history)] == history
        # A summary cannot claim a reordered prefix of the recorded transcript.
        assert not reopened._write_compaction_checkpoint(
            "s", CompactionCheckpoint("Summary"), view_history, view,
        )


@pytest.mark.parametrize("backend", ["json", "sqlite"])
@pytest.mark.parametrize("spill", [False, True], ids=["ordinary-write", "spill-recovery"])
def test_late_result_keeps_caller_when_checkpoint_covered_it(tmp_path, backend, spill):
    import time

    from praisonaiagents.session import SqliteTranscriptStore
    from praisonaiagents.session.store import SessionMessage

    store_class = DefaultSessionStore if backend == "json" else SqliteTranscriptStore
    store = store_class(session_dir=str(tmp_path))
    store.add_user_message("s", "Look up an order")
    calls = [{"id": "late", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]
    store.add_message("s", "assistant", "", tool_calls=calls)
    assert store.append_compaction_checkpoint("s", "Earlier unfinished lookup")

    if spill:
        row = SessionMessage(role="tool", content="Found", timestamp=time.time(), tool_call_id="late")
        assert store._on_write_failure("s", [row], "synthetic spill")
    else:
        assert store.add_message("s", "tool", "Found", tool_call_id="late")

    reopened = store_class(session_dir=str(tmp_path))
    history = reopened.get_working_history("s")
    assert [m["role"] for m in history] == ["user", "assistant", "tool"]
    assert history[1]["tool_calls"][0]["id"] == history[2]["tool_call_id"] == "late"


@pytest.mark.parametrize("satisfactory", ["yes", "no", None])
def test_sync_reflection_persists_reply_without_tool_calls(tmp_path, satisfactory):
    client = _ScriptedClient(_response("Found order 42."))
    parsed = SimpleNamespace(reflection="Looks good", satisfactory=satisfactory) if satisfactory else None
    reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))])
    client._sync_client = SimpleNamespace(
        beta=SimpleNamespace(chat=SimpleNamespace(
            completions=SimpleNamespace(parse=lambda **kwargs: reply),
        )),
    )
    store = DefaultSessionStore(session_dir=str(tmp_path))
    agent = _agent(client, "reflection-no-tools", store, reflection=ReflectionConfig(max_iterations=1))

    assert agent.chat("Where is order 42?", stream=False) == "Found order 42."
    history = store.get_chat_history("reflection-no-tools")
    assert [(message["role"], message["content"]) for message in history] == [
        ("user", "Where is order 42?"),
        ("assistant", "Found order 42."),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("store_overrides", [False, True], ids=["default", "custom-writes"])
@pytest.mark.parametrize("scenario", ["staged", "mixed-stream", "async-only", "stream-only"])
async def test_shared_autosave_keeps_nudge_and_replies(tmp_path, monkeypatch, scenario, store_overrides):
    entered, release = asyncio.Event(), asyncio.Event()

    class PausedClient(_ScriptedClient):
        def __init__(self):
            super().__init__()
            delta = SimpleNamespace(content="Stream answer", tool_calls=None)
            chunk = SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason="stop")])
            self._sync_client = SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: iter([chunk])))
            )

        async def acreate_completion(self, messages, **kwargs):
            if messages[-1]["content"] == "Outer":
                entered.set()
                await release.wait()
                return _response("Outer answer")
            return _response("Inner answer")

    class CustomStore(DefaultSessionStore):
        def add_message(self, *args, **kwargs):
            return super().add_message(*args, **kwargs)

    store_class = CustomStore if store_overrides else DefaultSessionStore
    store = store_class(session_dir=str(tmp_path))
    agent = _agent(PausedClient(), "overlap-nudge", store)
    agent.auto_save = "overlap-nudge"
    nudge_prompt = "Stream" if scenario == "stream-only" else "Inner"
    monkeypatch.setattr(
        agent, "_maybe_emit_nudge",
        lambda prompt: "Fixture nudge" if prompt == nudge_prompt else None,
    )

    def stream():
        return "".join(agent.iter_stream("Stream"))

    if scenario == "stream-only":
        assert await asyncio.to_thread(stream) == "Stream answer"
        expected = ["Stream", "Stream answer", "Fixture nudge"]
    elif scenario == "async-only":
        assert await agent.achat("Inner", stream=False) == "Inner answer"
        expected = ["Inner", "Inner answer", "Fixture nudge"]
    else:
        pending = asyncio.create_task(agent.achat("Outer", stream=False))
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            if scenario == "staged":
                assert await asyncio.to_thread(agent.run, "Inner", stream=False) == "Inner answer"
            else:
                assert await asyncio.to_thread(agent.chat, "Inner", stream=False) == "Inner answer"
                assert await asyncio.to_thread(stream) == "Stream answer"
        finally:
            release.set()
            assert await pending == "Outer answer"
        agent._auto_save_session()
        expected = ["Outer", "Inner", "Inner answer", "Fixture nudge"]
        if scenario == "mixed-stream":
            expected.extend(["Stream", "Stream answer"])
        expected.append("Outer answer")

    assert [message["content"] for message in agent.chat_history] == expected
    reopened = DefaultSessionStore(session_dir=str(tmp_path))
    actual = [message["content"] for message in reopened.get_chat_history("overlap-nudge")]
    assert actual.count("Fixture nudge") == 1, actual
    # Per-message stores append the completed outer turn when it is committed.
    if store_overrides and scenario in ("staged", "mixed-stream"):
        expected = [*expected[1:-1], expected[0], expected[-1]]
    assert actual == expected
