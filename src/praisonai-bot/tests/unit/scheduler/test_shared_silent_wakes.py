import asyncio
from dataclasses import dataclass
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, PropertyMock
from uuid import uuid4

import pytest

from praisonaiagents import Agent, ExecutionConfig, LearnConfig, MemoryConfig
from praisonaiagents.cli_backend.protocols import CliBackendResult
from praisonaiagents.model_harness.scripted import ScriptedModel, ScriptedReply
from praisonai_bot.scheduler.executor import ScheduledAgentExecutor


@dataclass
class Delivery:
    channel: str = "telegram"
    channel_id: str = "123"
    session_id: str = "shared"


@dataclass
class Job:
    delivery: Delivery
    id: str = "wake-test"
    name: str = "scheduler test"
    message: str = "Check if there is anything new"
    session_target: str = "main"
    agent_id: str = "monitor"


def scheduler_for(agent):
    delivered = []
    runner = Mock(spec=["mark_run"])
    executor = ScheduledAgentExecutor(
        runner,
        agent_resolver=lambda agent_id: agent,
        delivery_handler=lambda target, text: delivered.append(text),
    )
    return executor, delivered, runner


@pytest.fixture
def scenario(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))

    def make(outputs, tools=None, auto_save=None, *, prime=True, execution=None):
        worker = ScriptedModel(["prior answer", *outputs] if prime else outputs)
        agent = Agent(
            instructions="Check for updates", output="silent", rules=False,
            model=worker, tools=tools,
            execution=execution,
            memory=MemoryConfig(
                history=True, session_id="shared", user_id="user", auto_save=auto_save,
            ),
        )
        if prime:
            assert agent.chat("prior question") == "prior answer"
        executor, delivered, runner = scheduler_for(agent)
        return agent, worker, executor, delivered, runner

    return make


def assert_transcript(agent, expected):
    assert [m["content"] for m in agent._session_store.get_chat_history("shared")] == expected
    assert [m["content"] for m in agent.chat_history] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "output, target, persists",
    [
        ("NO_REPLY", "main", False),
        ("[SILENT]", "main", False),
        ("New details about NO_REPLY", "main", True),
        ("NO_REPLY", "isolated", True),
    ],
)
async def test_scheduled_wake_persistence(scenario, output, target, persists):
    agent, _, executor, delivered, runner = scenario([output])
    job = Job(delivery=Delivery(), session_target=target)

    result = await executor._execute_one(job)

    assert result.status == "succeeded"
    assert result.result == output
    assert delivered == ([output] if output.startswith("New details") else [])
    assert runner.mark_run.call_args.kwargs["status"] == "succeeded"
    expected = ["prior question", "prior answer"]
    if persists:
        expected += [job.message, output]
    assert_transcript(agent, expected)


@pytest.mark.asyncio
async def test_older_core_warns_and_keeps_scheduler_running(scenario, monkeypatch, caplog):
    from praisonaiagents.agent import turn_history

    agent, _, executor, delivered, _ = scenario(["wake update"])
    monkeypatch.delattr(turn_history, "chat_with_transcript_filter")
    job = Job(delivery=Delivery())

    assert (await executor._execute_one(job)).status == "succeeded"
    assert delivered == ["wake update"]
    assert "requires a newer praisonaiagents" in caplog.text
    assert_transcript(agent, ["prior question", "prior answer", job.message, "wake update"])


@pytest.mark.asyncio
async def test_first_shared_wake_sets_up_the_agent_session_store(scenario):
    agent, _, executor, delivered, _ = scenario(["first update"], prime=False)
    assert agent._session_store is None
    job = Job(delivery=Delivery())

    result = await executor._execute_one(job)

    assert result.status == "succeeded"
    assert delivered == ["first update"]
    assert_transcript(agent, [job.message, "first update"])

    model = ScriptedModel(["resumed answer"])
    resumed = Agent(
        instructions="Check for updates", output="silent", rules=False,
        model=model, memory=MemoryConfig(history=True, session_id="shared", user_id="user"),
    )
    assert await resumed.achat("Follow up") == "resumed answer"
    assert any(message.get("content") == "first update" for message in model.requests[0].messages)


@pytest.mark.asyncio
async def test_failed_shared_wake_discards_its_staged_prompt(scenario, monkeypatch):
    agent, _, executor, _, _ = scenario([])
    monkeypatch.setattr(
        agent, "_custom_llm_get_response", Mock(side_effect=RuntimeError("model failed")),
    )

    outcome = await executor._execute_one(Job(delivery=Delivery()))

    assert outcome.status == "failed"
    assert outcome.error == "model failed"
    assert_transcript(agent, ["prior question", "prior answer"])


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", ["visible update", "NO_REPLY"])
async def test_shared_wake_counts_usage_on_the_original_agent(scenario, reply):
    response = ScriptedReply(text=reply, usage={"prompt_tokens": 23, "completion_tokens": 7})
    agent, _, executor, _, _ = scenario([response], prime=False)

    result = await executor._execute_one(Job(delivery=Delivery()))

    assert result.status == "succeeded"
    assert agent.cost_summary["llm_calls"] == 1
    assert agent.cost_summary["tokens_in"] == 23
    assert agent.cost_summary["tokens_out"] == 7


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", ["NO_REPLY", "Visible update"])
async def test_shared_wake_runs_memory_and_learning_only_for_visible_turns(scenario, monkeypatch, reply):
    agent, _, executor, _, _ = scenario([reply])
    monkeypatch.setattr(agent, "_auto_memory", True)
    extract_memory = Mock()
    extract_learning = Mock()
    monkeypatch.setattr(agent, "_process_auto_memory", extract_memory)
    monkeypatch.setattr(agent, "_process_auto_learning", extract_learning)
    job = Job(delivery=Delivery())

    assert (await executor._execute_one(job)).status == "succeeded"

    if reply == "NO_REPLY":
        extract_memory.assert_not_called()
        extract_learning.assert_not_called()
    else:
        extract_memory.assert_called_once_with(job.message, reply)
        extract_learning.assert_called_once_with()


@pytest.mark.asyncio
async def test_visible_shared_wakes_advance_the_source_learning_nudge(scenario):
    agent, _, executor, _, _ = scenario(["NO_REPLY", "First update", "Second update"])
    agent._learn_config = LearnConfig(nudge_interval=2, nudge_min_tool_iters=0)
    job = Job(delivery=Delivery())

    for expected_count in (0, 1, 0):
        assert (await executor._execute_one(job)).status == "succeeded"
        assert getattr(agent, "_turns_since_nudge", 0) == expected_count

    nudges = [
        entry for entry in agent.chat_history
        if entry["role"] == "system" and entry["content"].startswith("[System nudge]")
    ]
    assert len(nudges) == 1


@pytest.mark.asyncio
async def test_repeated_silent_wakes_share_the_original_agent_budget(scenario, monkeypatch):
    response = ScriptedReply(text="NO_REPLY", usage={"prompt_tokens": 23, "completion_tokens": 7})
    agent, worker, executor, delivered, _ = scenario(
        [response, response, response], prime=False, execution=ExecutionConfig(max_budget=1.0),
    )
    monkeypatch.setattr(agent, "_calculate_llm_cost", lambda *args, **kwargs: 0.6)
    job = Job(delivery=Delivery())

    assert (await executor._execute_one(job)).status == "succeeded"
    assert agent.total_cost == pytest.approx(0.6)
    await executor._execute_one(job)
    assert agent.total_cost == pytest.approx(1.2)
    stopped = await executor._execute_one(job)
    assert stopped.status == "failed"
    assert "exceeded budget" in stopped.error
    assert worker.request_count == 2
    assert delivered == []


@pytest.mark.asyncio
async def test_shared_wake_reads_budget_spent_after_the_fork(scenario, monkeypatch):
    agent, worker, executor, _, _ = scenario(
        ["NO_REPLY"], prime=False, execution=ExecutionConfig(max_budget=1.0),
    )
    usage_sink = Agent._llm_usage_sink

    def charge_source_before_request(fork, *args, **kwargs):
        with agent._cost_lock:
            agent._total_cost = 1.0
        return usage_sink(fork, *args, **kwargs)

    monkeypatch.setattr(Agent, "_llm_usage_sink", charge_source_before_request)
    outcome = await executor._execute_one(Job(delivery=Delivery()))

    assert outcome.status == "failed"
    assert "exceeded budget" in outcome.error
    assert worker.request_count == 0


@pytest.mark.asyncio
async def test_shared_wake_waits_for_attended_sync_history(scenario, monkeypatch):
    from praisonaiagents.agent import turn_lock

    agent, worker, executor, delivered, _ = scenario(["attended answer", "wake update"])
    attended_entered = Event()
    release_attended = Event()
    wake_waiting = Event()
    complete = worker._completion_with_retry
    thread_lock = turn_lock._thread_lock

    def pause_attended(**kwargs):
        result = complete(**kwargs)
        if not attended_entered.is_set():
            attended_entered.set()
            assert release_attended.wait(timeout=10)
        return result

    def watch_turn_lock(candidate):
        lock = thread_lock(candidate)
        if lock is agent._turn_lock and lock.locked():
            wake_waiting.set()
        return lock

    monkeypatch.setattr(worker, "_completion_with_retry", pause_attended)
    monkeypatch.setattr(turn_lock, "_thread_lock", watch_turn_lock)
    attended = asyncio.create_task(asyncio.to_thread(agent.chat, "attended question"))
    wake = None
    try:
        assert await asyncio.to_thread(attended_entered.wait, 5)
        wake = asyncio.create_task(executor._execute_one(Job(delivery=Delivery())))
        assert await asyncio.to_thread(wake_waiting.wait, 5)
    finally:
        release_attended.set()
        assert await attended == "attended answer"
        if wake is not None:
            assert (await wake).status == "succeeded"

    assert delivered == ["wake update"]
    assert any(m["content"] == "attended answer" for m in worker.requests[-1].messages)


@pytest.mark.asyncio
async def test_attended_compaction_keeps_a_wake_committed_during_the_model_call(scenario, monkeypatch):
    from praisonaiagents.context.policy import CompactionRoute

    agent, _, executor, delivered, _ = scenario(["attended answer", "wake update"])
    paused = asyncio.Event()
    release = asyncio.Event()
    original = agent._custom_llm_get_response_async

    async def compact_attended(messages, **kwargs):
        summary = {"role": "system", "content": "Summary of earlier turns"}
        return CompactionRoute.COMPACT_NEEDED, [summary, messages[-1]]

    async def pause_attended(llm_kwargs):
        result = await original(llm_kwargs)
        paused.set()
        await asyncio.wait_for(release.wait(), timeout=10)
        return result

    monkeypatch.setattr(agent, "_compute_context_budget_and_route_async", compact_attended)
    monkeypatch.setattr(agent, "_custom_llm_get_response_async", pause_attended)
    attended = asyncio.create_task(agent.achat("attended question"))
    job = Job(delivery=Delivery())
    try:
        await asyncio.wait_for(paused.wait(), timeout=5)
        assert (await executor._execute_one(job)).status == "succeeded"
    finally:
        release.set()
        assert await attended == "attended answer"

    assert delivered == ["wake update"]
    assert [m["content"] for m in agent.chat_history] == [
        "Summary of earlier turns", "attended question", job.message, "wake update", "attended answer",
    ]
    assert [m["content"] for m in agent._session_store.get_chat_history("shared")][-4:] == [
        "attended question", job.message, "wake update", "attended answer",
    ]


@pytest.mark.asyncio
async def test_shared_wake_persists_the_answer_after_a_tool_call(scenario):
    calls = []

    def read_update() -> str:
        """Read the current update."""
        calls.append("called")
        return "latest data"

    agent, worker, executor, delivered, _ = scenario(
        [ScriptedModel.tool_call("read_update"), "new result"], tools=[read_update],
    )
    job = Job(delivery=Delivery())
    result = await executor._execute_one(job)

    assert result.status == "succeeded"
    assert calls == ["called"]
    assert delivered == ["new result"]
    assert any(
        message["role"] == "tool" and "latest data" in str(message["content"])
        for message in worker.requests[-1].messages
    ), worker.requests[-1].messages
    # The tool call and its result are kept in front of the answer.
    assert_transcript(
        agent, ["prior question", "prior answer", job.message, "", '"latest data"', "new result"],
    )


@pytest.mark.asyncio
async def test_silent_wake_leaves_no_tool_call_behind(scenario):
    def read_update() -> str:
        """Read the current update."""
        return "latest data"

    agent, _, executor, delivered, _ = scenario(
        [ScriptedModel.tool_call("read_update"), "NO_REPLY"], tools=[read_update],
    )
    result = await executor._execute_one(Job(delivery=Delivery()))

    assert result.status == "succeeded"
    assert delivered == []
    assert_transcript(agent, ["prior question", "prior answer"])


@pytest.mark.asyncio
@pytest.mark.parametrize("same_prompt", [False, True])
async def test_silent_wake_preserves_an_attended_turn(scenario, monkeypatch, same_prompt):
    agent, worker, executor, delivered, _ = scenario(["NO_REPLY", "attended answer"])
    entered = Event()
    release = Event()
    original = worker._completion_with_retry

    def pause_wake(**kwargs):
        result = original(**kwargs)
        entered.set()
        assert release.wait(timeout=10)
        return result

    monkeypatch.setattr(worker, "_completion_with_retry", pause_wake)
    job = Job(delivery=Delivery())
    attended_prompt = job.message if same_prompt else "attended question"
    wake = asyncio.create_task(executor._execute_one(job))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        assert await agent.achat(attended_prompt) == "attended answer"
    finally:
        release.set()
        await wake

    assert wake.result().status == "succeeded"
    assert delivered == []
    assert_transcript(agent, ["prior question", "prior answer", attended_prompt, "attended answer"])


@pytest.mark.asyncio
@pytest.mark.parametrize("wake_reply", ["NO_REPLY", "wake update"])
async def test_only_visible_wakes_save_custom_store_checkpoints(scenario, monkeypatch, wake_reply):
    from praisonaiagents.context.policy import CompactionRoute

    agent, _, executor, _, _ = scenario([wake_reply])
    original_store = agent._session_store

    class CustomStore:
        append_compaction_checkpoint = Mock()

        def __getattr__(self, name):
            if name.startswith("_"):
                raise AttributeError(name)
            return getattr(original_store, name)

    store = CustomStore()
    agent._session_store = store

    def compact(fork, messages, **kwargs):
        recap = {"role": "system", "content": "Wake checkpoint"}
        fork._persist_compaction_checkpoint(SimpleNamespace(summary=recap["content"]), messages, [recap])
        return CompactionRoute.COMPACT_NEEDED, messages

    monkeypatch.setattr(Agent, "_compute_context_budget_and_route", compact)
    assert (await executor._execute_one(Job(delivery=Delivery()))).status == "succeeded"

    if wake_reply == "NO_REPLY":
        store.append_compaction_checkpoint.assert_not_called()
    else:
        store.append_compaction_checkpoint.assert_called_once_with(
            "shared", "Wake checkpoint", tokens_before=0, tokens_after=0,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(("wake_reply", "attended_compaction"), [
    ("wake update", False), ("NO_REPLY", False), ("wake update", True),
])
async def test_wake_checkpoint_keeps_later_attended_messages_on_resume(
    scenario, monkeypatch, wake_reply, attended_compaction,
):
    from praisonaiagents.context.policy import CompactionRoute

    agent, _, executor, delivered, _ = scenario([wake_reply, "attended answer"])
    store = agent._session_store
    assert store.append_compaction_checkpoint("shared", "Earlier checkpoint")
    entered = Event()
    release = Event()
    store.add_user_message("shared", "old turn after the recap")
    store.add_assistant_message("shared", "old reply after the recap")

    def compact_wake(fork, messages, **kwargs):
        history = fork._read_session_view("shared")
        recap = {"role": "system", "content": "Summary before attended turn"}
        fork._persist_compaction_checkpoint(
            SimpleNamespace(summary=recap["content"]), history, [recap], fork._compaction_view,
        )
        return CompactionRoute.COMPACT_NEEDED, messages

    monkeypatch.setattr(Agent, "_compute_context_budget_and_route", compact_wake)

    async def compact_attended(messages, **kwargs):
        await asyncio.to_thread(
            agent._persist_compaction_checkpoint, SimpleNamespace(summary="Attended checkpoint"),
        )
        return CompactionRoute.COMPACT_NEEDED, messages

    if attended_compaction:
        monkeypatch.setattr(agent, "_compute_context_budget_and_route_async", compact_attended)

    worker = agent.llm_instance
    original = worker._completion_with_retry

    def pause_wake(**kwargs):
        result = original(**kwargs)
        entered.set()
        assert release.wait(timeout=10)
        return result

    monkeypatch.setattr(worker, "_completion_with_retry", pause_wake)
    job = Job(delivery=Delivery())
    wake = asyncio.create_task(executor._execute_one(job))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        assert await agent.achat("attended question") == "attended answer"
    finally:
        release.set()
        await wake

    assert wake.result().status == "succeeded"
    messages = [m["content"] for m in store.get_working_history("shared")]
    if wake_reply == "NO_REPLY":
        assert delivered == []
        assert messages == [
            "Earlier checkpoint", "old turn after the recap", "old reply after the recap",
            "attended question", "attended answer",
        ]
    elif attended_compaction:
        assert delivered == [wake_reply]
        assert messages[0] == "Attended checkpoint"
        assert messages[-3:] == ["attended answer", job.message, wake_reply]
    else:
        assert delivered == [wake_reply]
        assert messages[0].endswith("Summary before attended turn")
        assert messages[1:] == ["attended question", "attended answer", job.message, wake_reply]


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_wake_before_write", [False, True])
async def test_attended_checkpoint_excludes_provisional_wake_history(
    scenario, monkeypatch, finish_wake_before_write,
):
    from praisonaiagents.context.policy import CompactionRoute

    agent, worker, executor, delivered, _ = scenario(["NO_REPLY", "attended answer"])
    job = Job(delivery=Delivery())
    store = agent._session_store
    assert store.append_compaction_checkpoint("shared", "Earlier checkpoint")
    entered = Event()
    release = Event()
    original = worker._completion_with_retry

    def pause_wake(**kwargs):
        response = original(**kwargs)
        entered.set()
        assert release.wait(timeout=10)
        return response

    monkeypatch.setattr(worker, "_completion_with_retry", pause_wake)
    wake = asyncio.create_task(executor._execute_one(job))
    summarized = []

    async def compact_attended(messages, **kwargs):
        summarized.extend(m["content"] for m in messages)
        if finish_wake_before_write:
            release.set()
            await wake
        summary = " | ".join(summarized)
        await asyncio.to_thread(agent._persist_compaction_checkpoint, SimpleNamespace(summary=summary))
        return CompactionRoute.COMPACT_NEEDED, [{"role": "system", "content": summary}, *messages]

    monkeypatch.setattr(agent, "_compute_context_budget_and_route_async", compact_attended)
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        assert await agent.achat("attended question") == "attended answer"
    finally:
        release.set()
        await wake

    assert job.message not in summarized
    assert delivered == []
    resumed = [m["content"] for m in store.get_working_history("shared")]
    assert resumed[0] == " | ".join(summarized)
    assert resumed[-1] == "attended answer"
    assert all(job.message not in m["content"] for m in agent.chat_history)


@pytest.mark.asyncio
@pytest.mark.parametrize("wake_reply", ["NO_REPLY", "wake update"])
@pytest.mark.parametrize("save_target", ["archive", "shared"])
async def test_auto_save_waits_for_shared_wake_to_finish(scenario, monkeypatch, wake_reply, save_target):
    agent, worker, executor, delivered, _ = scenario(
        [wake_reply, "attended answer"], auto_save=save_target,
    )
    entered = Event()
    release = Event()
    original = worker._completion_with_retry

    def pause_wake(**kwargs):
        result = original(**kwargs)
        entered.set()
        assert release.wait(timeout=10)
        return result

    monkeypatch.setattr(worker, "_completion_with_retry", pause_wake)
    job = Job(delivery=Delivery())
    wake = asyncio.create_task(executor._execute_one(job))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        assert await agent.achat("attended question") == "attended answer"
        await asyncio.to_thread(agent._auto_save_session)
        messages = agent._session_store.get_chat_history(save_target)
        assert job.message not in [m["content"] for m in messages]
    finally:
        release.set()
        await wake

    assert wake.result().status == "succeeded"
    saved = [m["content"] for m in agent._session_store.get_chat_history(save_target)]
    assert saved.count("attended question") == saved.count("attended answer") == 1
    if wake_reply == "NO_REPLY":
        assert job.message not in saved
        assert wake_reply not in saved
        assert delivered == []
    else:
        assert saved.count(job.message) == saved.count(wake_reply) == 1
        assert delivered == [wake_reply]


@pytest.mark.asyncio
@pytest.mark.parametrize("wake_reply", ["NO_REPLY", "wake update"])
@pytest.mark.parametrize("use_fallback", [False, True])
async def test_deferred_tool_results_follow_the_owning_turn(
    scenario, monkeypatch, wake_reply, use_fallback,
):
    from praisonaiagents.tools.call_executor import defer, get_deferred_resolver

    handles = [uuid4().hex for _ in range(2)]
    calls = iter(handles)
    resolver = get_deferred_resolver()

    def lookup():
        """Start a lookup and return its handle."""
        return defer(handle_id=next(calls))

    agent, worker, executor, _, _ = scenario([
        ScriptedModel.tool_call("lookup", {}),
        "attended answer",
        ScriptedModel.tool_call("lookup", {}),
        wake_reply,
    ], tools=[lookup])
    try:
        assert await asyncio.to_thread(agent.chat, "attended question") == "attended answer"
        if use_fallback:
            class Unavailable(RuntimeError):
                status_code = 503

            agent.fallback_models = [ScriptedModel([ScriptedModel.tool_call("lookup", {}), wake_reply])]
            monkeypatch.setattr(worker, "get_response", Mock(side_effect=Unavailable("503 overloaded")))
        assert (await executor._execute_one(Job(delivery=Delivery()))).status == "succeeded"
        assert resolver.resolve(handles[0], "attended result")
        assert resolver.resolve(handles[1], "wake result")
    finally:
        for handle in handles:
            resolver.cancel(handle)

    contents = [message["content"] for message in agent.chat_history]
    assert "[deferred:lookup] attended result" in contents
    assert ("[deferred:lookup] wake result" in contents) is (wake_reply != "NO_REPLY")


@pytest.mark.asyncio
@pytest.mark.parametrize("wake_reply", ["NO_REPLY", "wake update"])
async def test_native_wake_keeps_only_visible_deferred_tool_results(monkeypatch, tmp_path, wake_reply):
    from praisonaiagents.llm.openai_client import OpenAIClient
    from praisonaiagents.tools.call_executor import defer, get_deferred_resolver

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    monkeypatch.setattr(OpenAIClient, "_use_responses_api", lambda self, model: False)
    handle = uuid4().hex
    resolver = get_deferred_resolver()

    def lookup():
        """Start a lookup."""
        return defer(handle_id=handle)

    tool_call = SimpleNamespace(id="lookup-call", type="function",
                                function=SimpleNamespace(name="lookup", arguments="{}"))
    replies = [
        SimpleNamespace(content=None, tool_calls=[tool_call]),
        SimpleNamespace(content=wake_reply, tool_calls=None),
    ]
    create = AsyncMock(side_effect=[
        SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=reason)], usage=None)
        for message, reason in zip(replies, ("tool_calls", "stop"))
    ])
    provider = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(OpenAIClient, "async_client", PropertyMock(return_value=provider))
    agent = Agent(model="gpt-4o-mini", instructions="Check for updates", tools=[lookup],
                  output="silent", rules=False)
    executor, delivered, _ = scheduler_for(agent)
    try:
        assert (await executor._execute_one(Job(delivery=Delivery()))).status == "succeeded"
        assert resolver.resolve(handle, "completed lookup")
    finally:
        resolver.cancel(handle)

    messages = [message["content"] for message in agent.chat_history]
    assert ("[deferred:lookup] completed lookup" in messages) is (wake_reply != "NO_REPLY")
    assert delivered == ([] if wake_reply == "NO_REPLY" else [wake_reply])


@pytest.mark.asyncio
@pytest.mark.parametrize("wake_reply", ["NO_REPLY", "wake update"])
@pytest.mark.parametrize("wake_first", [False, True])
async def test_cli_wake_preserves_visible_history_and_resume_state(
    monkeypatch, tmp_path, wake_reply, wake_first,
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    replies = iter([wake_reply, "attended answer"] if wake_first else ["attended answer", wake_reply])
    bindings = []

    class Backend:
        async def execute(self, prompt, **kwargs):
            bindings.append(kwargs["session"])
            return CliBackendResult(content=next(replies))

        async def stream(self, prompt, **kwargs):
            yield None

    agent = Agent(
        instructions="Check for updates", output="silent", rules=False,
        model=ScriptedModel([]), cli_backend=Backend(),
    )
    if not wake_first:
        assert await agent.achat("attended question") == "attended answer"
    executor, delivered, _ = scheduler_for(agent)

    job = Job(delivery=Delivery())
    result = await executor._execute_one(job)

    assert result.status == "succeeded"
    attended = ["attended question", "attended answer"]
    expected = [] if wake_first else attended.copy()
    if wake_reply != "NO_REPLY":
        expected.extend([job.message, wake_reply])
    if wake_first:
        assert await agent.achat("attended question") == "attended answer"
        expected.extend(attended)

    assert bindings[0].session_id == bindings[1].session_id, bindings
    assert [binding.is_resume for binding in bindings] == [False, True]
    assert delivered == ([] if wake_reply == "NO_REPLY" else [wake_reply])
    assert [message["content"] for message in agent.chat_history] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["main", "isolated"])
@pytest.mark.parametrize("reason", ["timeout", "cancelled", None])
async def test_a_job_whose_turn_was_cut_has_failed(scenario, monkeypatch, target, reason):
    """LiteLLM replies with a notice when a limit or a cancel ends a turn; the native route raises."""
    from praisonaiagents.agent.tool_execution import _active_turn_cancel

    agent, _, executor, delivered, runner = scenario([])
    notice = f"Task interrupted: {reason or 'timeout'}"

    def respond(self, *args, **kwargs):
        if reason:  # else the model's own answer reads like the notice
            _active_turn_cancel.get()[2]["notice"] = notice
        return notice

    monkeypatch.setattr(Agent, "_custom_llm_get_response", respond)
    result = await executor._execute_one(Job(delivery=Delivery(), session_target=target))

    if reason is None:
        assert (result.status, delivered) == ("succeeded", [notice])
        return
    assert (result.status, result.error, delivered) == ("failed", notice, [])
    assert runner.mark_run.call_args.kwargs["status"] == "failed"
    if target == "main":  # and the shared conversation does not keep the notice
        assert_transcript(agent, ["prior question", "prior answer"])


@pytest.mark.asyncio
async def test_an_older_core_without_the_turn_record_still_runs_jobs(scenario, monkeypatch):
    from praisonaiagents.agent import chat_mixin

    _, _, executor, delivered, _ = scenario(["update"])
    monkeypatch.delattr(chat_mixin, "chat_or_raise_if_cut")
    assert (await executor._execute_one(Job(delivery=Delivery(), session_target="isolated"))).status == "succeeded"
    assert delivered == ["update"]
