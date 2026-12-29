"""Regression tests: run_trials attempts are isolated from each other and from
the live agent, and async evaluation never runs blocking calls on the loop."""
import asyncio
import threading
from types import SimpleNamespace

import pytest

from praisonaiagents import Agent
from praisonaiagents.eval import EvalCase, EvalPackage, run_trials
from praisonaiagents.eval.loop import EvaluationLoop
from praisonaiagents.eval.trials import _isolated_agent_copy


def _agent(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local-fake")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    return Agent(name="iso", instructions="help", llm="gpt-4o-mini", output="silent")


def test_attempt_copy_has_own_history(monkeypatch, tmp_path):
    agent = _agent(monkeypatch, tmp_path)
    clone = _isolated_agent_copy(agent)
    clone.chat_history.append({"role": "user", "content": "eval"})
    assert agent.chat_history == []
    assert _isolated_agent_copy(agent).chat_history == []


def test_attempt_copy_never_writes_memory(monkeypatch, tmp_path):
    agent = _agent(monkeypatch, tmp_path)
    writes = []
    store = lambda text, *a, **k: writes.append(text)
    agent._memory_instance = SimpleNamespace(store_long_term=store, store_short_term=store)
    clone = _isolated_agent_copy(agent)
    clone._persist_memory_turn("q", "a")
    clone.store_memory("fact", memory_type="long_term")
    assert writes == []
    assert clone._memory_instance is agent._memory_instance  # recall still works
    agent._persist_memory_turn("q", "a")  # the live agent still persists
    assert writes


def test_run_trials_attempts_do_not_see_each_other(monkeypatch, tmp_path):
    agent = _agent(monkeypatch, tmp_path)
    seen = []

    def fake_chat(self, prompt, **kwargs):
        seen.append([m["content"] for m in self.chat_history])
        self.chat_history.append({"role": "user", "content": prompt})
        self.chat_history.append({"role": "assistant", "content": "answer"})
        return "answer"

    monkeypatch.setattr(Agent, "chat", fake_chat)
    pkg = EvalPackage(name="p", cases=[
        EvalCase(name="c1", input="Q1", verify=lambda o, e: True),
        EvalCase(name="c2", input="Q2", verify=lambda o, e: True),
    ])
    run_trials(agent, pkg, k=2, concurrency=1)
    assert seen == [[], [], [], []]
    assert agent.chat_history == []


@pytest.mark.parametrize("capture_record", [True, False])
def test_trials_only_credit_tools_called_in_this_attempt(monkeypatch, tmp_path, capture_record):
    agent = _agent(monkeypatch, tmp_path)
    previous = {"role": "tool", "name": "search", "content": "result"}
    agent.chat_history.append(previous)

    def fake_chat(self, prompt, **kwargs):
        assert self.chat_history == [previous]
        if prompt == "repeat":
            # A new call can produce the same message after history is trimmed.
            self.chat_history[:] = [dict(previous)]
        return "answer"

    monkeypatch.setattr(Agent, "chat", fake_chat)
    package = EvalPackage(name="tools", cases=[
        EvalCase(name=name, input=name, metadata={"expected_tools": ["search"]})
        for name in ("skip", "repeat")
    ])
    report = run_trials(agent, package, k=2, concurrency=2, capture_record=capture_record)

    assert report.pass_rates() == {"skip": 0.0, "repeat": 1.0}
    for name, expected in (("skip", []), ("repeat", ["search"])):
        for attempt in report.attempts[name]:
            assert attempt.stop_reason == "completed"
            if capture_record:
                assert attempt.record["tool_calls"] == expected
    assert agent.chat_history == [previous]


@pytest.mark.parametrize("capture_record", [True, False])
def test_trials_complete_when_optional_history_cannot_be_read(capture_record):
    class CustomAgent:
        @property
        def chat_history(self):
            raise RuntimeError("history unavailable")

        def chat(self, prompt):
            return f"answered {prompt}"

    package = EvalPackage(name="custom", cases=[
        EvalCase(
            name="verify", input="question", expected="answered question",
            verify=lambda output, expected: output == expected,
        ),
    ])

    report = run_trials(CustomAgent(), package, capture_record=capture_record)

    attempt = report.attempts["verify"][0]
    assert attempt.stop_reason == "completed"
    assert attempt.output == "answered question"
    assert report.pass_rates() == {"verify": 1.0}
    if capture_record:
        assert attempt.record["tool_calls"] == []
    else:
        assert attempt.record is None


def test_trials_only_credit_response_tools_when_prior_history_is_unavailable():
    class RecoveringHistoryAgent:
        history_ready = False

        @property
        def chat_history(self):
            if not self.history_ready:
                raise RuntimeError("history unavailable before chat")
            return [{"role": "tool", "name": "cached", "content": "old result"}]

        def chat(self, prompt):
            self.history_ready = True
            return SimpleNamespace(tool_calls=[SimpleNamespace(name="lookup")])

    package = EvalPackage(name="unreadable-history", cases=[
        EvalCase(name=tool, input="question", metadata={"expected_tools": [tool]})
        for tool in ("cached", "lookup")
    ])

    report = run_trials(RecoveringHistoryAgent(), package)

    assert report.pass_rates() == {"cached": 0.0, "lookup": 1.0}
    for attempts in report.attempts.values():
        assert attempts[0].stop_reason == "completed"
        assert attempts[0].record["tool_calls"] == ["lookup"]


def test_run_until_async_runs_sync_chat_off_loop():
    loop_thread = threading.get_ident()
    threads = []

    class SyncOnlyAgent:
        def chat(self, prompt):
            threads.append(threading.get_ident())
            return "out"

    judge = SimpleNamespace(run=lambda **k: SimpleNamespace(score=9.0, reasoning="ok", suggestions=[]))

    async def _go():
        loop = EvaluationLoop(agent=SyncOnlyAgent(), criteria="c", judge=judge)
        return await loop.run_async("p")

    result = asyncio.run(_go())
    assert result.success is True
    assert threads and all(t != loop_thread for t in threads)


@pytest.mark.asyncio
async def test_run_until_async_prefers_achat():
    calls = []

    class AsyncAgent:
        async def achat(self, prompt):
            calls.append(prompt)
            return "out"

        def chat(self, prompt):  # pragma: no cover - must not be used
            raise AssertionError("sync chat used on the event loop")

    judge = SimpleNamespace(run=lambda **k: SimpleNamespace(score=9.0, reasoning="ok", suggestions=[]))
    result = await EvaluationLoop(agent=AsyncAgent(), criteria="c", judge=judge).run_async("p")
    assert result.success is True and calls == ["p"]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_metric", [False, True])
async def test_async_loop_scores_off_loop(use_metric):
    loop_thread = threading.get_ident()
    threads = []

    def score():
        threads.append(threading.get_ident())
        return 9.0

    settings = (
        {"metric": lambda output: score()}
        if use_metric
        else {"judge": SimpleNamespace(run=lambda **kwargs: SimpleNamespace(score=score()))}
    )
    agent = SimpleNamespace(chat=lambda prompt: "out")
    result = await EvaluationLoop(agent=agent, criteria="c", **settings).run_async("p")

    assert result.success
    assert threads and all(thread != loop_thread for thread in threads)


def test_run_trials_reports_copy_failure_without_using_live_agent():
    class UncopyableAgent:
        def __copy__(self):
            return self

        def chat(self, prompt):
            raise AssertionError("the live agent must never run an eval attempt")

    package = EvalPackage(name="eval", cases=[EvalCase(name="isolated", input="q")])
    report = run_trials(UncopyableAgent(), package, k=1)

    attempt = report.attempts["isolated"][0]
    assert attempt.stop_reason == "error"
    assert "independent copy" in attempt.record["error"]


def test_eval_clone_does_not_persist_to_live_session(monkeypatch, tmp_path):
    agent = _agent(monkeypatch, tmp_path)
    writes = []
    store = SimpleNamespace(add_user_message=lambda *args: writes.append(args))
    agent._session_store = store
    agent._session_id = "live-session"
    agent.auto_save = "live-session"

    def fake_chat(self, prompt, **kwargs):
        self._persist_message("user", prompt)
        return "out"

    monkeypatch.setattr(Agent, "chat", fake_chat)
    package = EvalPackage(name="eval", cases=[EvalCase(name="detached", input="q")])
    report = run_trials(agent, package, k=1)

    assert report.attempts["detached"][0].stop_reason == "completed"
    assert not writes
    agent.chat("live")
    assert writes == [("live-session", "live")]


@pytest.mark.asyncio
async def test_eval_clone_async_memory_writes_are_disabled(monkeypatch, tmp_path):
    agent = _agent(monkeypatch, tmp_path)
    writes = []
    agent._memory_instance = SimpleNamespace(store_short_term=lambda *args, **kwargs: writes.append(args))
    clone = _isolated_agent_copy(agent)

    assert await clone.astore_memory("eval sample") is None
    assert not writes
    await agent.astore_memory("live sample")
    assert writes and writes[0][0] == "live sample"


@pytest.mark.parametrize("mode", ["agentic", "propose"])
def test_eval_clone_leaves_automatic_learning_read_only(monkeypatch, tmp_path, mode):
    agent = _agent(monkeypatch, tmp_path)
    calls = []
    agent._learn_config = SimpleNamespace(mode=mode)
    agent._memory_instance = SimpleNamespace(
        learn=SimpleNamespace(process_conversation=lambda **kwargs: calls.append(kwargs))
    )
    agent.chat_history.append({"role": "assistant", "content": "prior answer"})

    _isolated_agent_copy(agent)._process_auto_learning()
    assert not calls
    agent._process_auto_learning()
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_async_loop_keeps_legacy_chat_async_support():
    from unittest.mock import AsyncMock, MagicMock

    agent = MagicMock()
    agent.chat_async = AsyncMock(return_value="out")
    judge = SimpleNamespace(run=lambda **kwargs: SimpleNamespace(score=9.0))
    result = await EvaluationLoop(agent=agent, criteria="c", judge=judge).run_async("prompt")

    assert result.success
    agent.chat_async.assert_awaited_once_with("prompt")
