"""arun()/astart() must auto-save the session and output_file like run()/start()."""

import asyncio
import copy
import logging
import threading

import pytest

from praisonaiagents import Agent
from praisonaiagents.agent.execution_mixin import _TURN_PERSIST_OWNER
from praisonaiagents.agent.turn_lock import _keep_aturn_until, _loop_lock, serial_aturn
from praisonaiagents.config import MemoryConfig, OutputConfig
from praisonaiagents.session import DefaultSessionStore


@pytest.fixture(autouse=True)
def isolated_project(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_PROJECT_ROOT", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _agent(monkeypatch, *, auto_save="test-session"):
    agent = Agent(instructions="test", output="silent")
    agent.auto_save = auto_save
    saves = []

    async def fake_achat(prompt, **kwargs):
        return "reply"

    monkeypatch.setattr(agent, "achat", fake_achat)
    monkeypatch.setattr(agent, "_auto_save_session", lambda: saves.append(1))
    return agent, saves


@pytest.mark.parametrize("method", ["arun", "astart"])
def test_async_entry_points_auto_save_session(monkeypatch, method):
    agent, saves = _agent(monkeypatch)

    result = asyncio.run(getattr(agent, method)("hi"))

    assert result == "reply"
    assert saves == [1]


def test_astart_saves_output_file(monkeypatch):
    agent, _ = _agent(monkeypatch)
    written = []
    agent._output_file = "out.txt"
    monkeypatch.setattr(agent, "_save_output_to_file", written.append)

    asyncio.run(agent.astart("hi"))

    assert written == ["reply"]


def test_disabled_auto_save_skips_the_worker(monkeypatch):
    agent, saves = _agent(monkeypatch, auto_save=None)

    assert asyncio.run(agent.arun("hi")) == "reply"
    assert saves == []


def test_managed_backend_saves_only_once(monkeypatch):
    class Backend:
        async def execute(self, prompt, **kwargs):
            return "reply"

    agent = Agent(instructions="test", backend=Backend(), output="silent")
    agent.auto_save = "test-session"
    saves = []
    monkeypatch.setattr(agent, "_auto_save_session", lambda: saves.append(1))

    assert asyncio.run(agent.arun("hi")) == "reply"
    assert saves == [1]



@pytest.mark.asyncio
@pytest.mark.parametrize(("save", "cancel_first", "nested"), [
    ("session", False, False),
    ("session", True, True),
    ("output", False, False),
    ("output", True, False),
])
async def test_next_turn_waits_for_async_persistence(
    monkeypatch, tmp_path, save, cancel_first, nested,
):
    memory = MemoryConfig(history=True, auto_save="test-session") if save == "session" else None
    output = OutputConfig(output_file="out.txt") if save == "output" else "silent"
    agent = Agent(instructions="test", memory=memory, output=output)
    prompts = []
    first_write = asyncio.Event()
    release_write = threading.Event()
    loop = asyncio.get_running_loop()

    async def complete_turn(prompt, **kwargs):
        prompts.append(prompt)
        result = f"reply to {prompt}"
        agent._append_to_chat_history({"role": "user", "content": prompt})
        agent._append_to_chat_history({"role": "assistant", "content": result})
        return result

    def wait_before_first_write(*args):
        if not first_write.is_set():
            loop.call_soon_threadsafe(first_write.set)
            assert release_write.wait(timeout=5)
        return writer(*args)

    monkeypatch.setattr(agent, "_achat_impl", complete_turn)
    if save == "session":
        agent._session_store = DefaultSessionStore(session_dir=str(tmp_path / "sessions"))
        writer = agent._auto_save_session
        monkeypatch.setattr(agent, "_auto_save_session", wait_before_first_write)
        if nested:
            @serial_aturn
            async def outer_turn(agent):
                return await agent.arun("first")

            first = asyncio.create_task(outer_turn(agent))
        else:
            first = asyncio.create_task(agent.arun("first"))
    else:
        writer = agent._save_output_to_file
        monkeypatch.setattr(agent, "_save_output_to_file", wait_before_first_write)
        first = asyncio.create_task(agent.astart("first"))

    tasks = [first]
    second_started = asyncio.Event()

    async def start_second():
        second_started.set()
        return await agent.astart("second")

    try:
        await asyncio.wait_for(first_write.wait(), timeout=5)
        if cancel_first:
            first.cancel()
            # The caller must be done while the writer is still paused.
            done, _ = await asyncio.wait({first}, timeout=0.5)
            assert first in done, "cancellation stayed pending until the write finished"
            assert first.cancelled()
        if nested:
            assert _loop_lock(agent).locked()
        tasks.append(asyncio.create_task(start_second()))
        await asyncio.wait_for(second_started.wait(), timeout=5)
        assert prompts == ["first"]
    finally:
        release_write.set()
        results = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=5)

    if cancel_first:
        assert isinstance(results[0], asyncio.CancelledError)
    else:
        assert results[0] == "reply to first"
    assert results[1] == "reply to second"
    if save == "session":
        history = agent._session_store.get_chat_history("test-session")
        assert [message["content"] for message in history] == [
            "first", "reply to first", "second", "reply to second",
        ]
    else:
        assert (tmp_path / "out.txt").read_text() == "reply to second"


@pytest.mark.asyncio
async def test_detached_child_queues_after_its_turn_exits():
    class AgentTurn:
        @serial_aturn
        async def nested(self):
            entered.set()

        @serial_aturn
        async def outer(self):
            writer = asyncio.create_task(release_write.wait())
            _keep_aturn_until(self, writer)

            async def child():
                await resume_child.wait()
                attempting.set()
                await self.nested()

            return writer, asyncio.create_task(child())

    release_write = asyncio.Event()
    resume_child = asyncio.Event()
    attempting = asyncio.Event()
    entered = asyncio.Event()
    writer, child = await AgentTurn().outer()
    try:
        resume_child.set()
        await asyncio.wait_for(attempting.wait(), timeout=5)
        assert not entered.is_set()
    finally:
        release_write.set()
        await asyncio.wait_for(asyncio.gather(writer, child), timeout=5)

    assert entered.is_set()


@pytest.mark.asyncio
async def test_nested_timeout_keeps_output_writes_in_turn_order(monkeypatch):
    agent = Agent(instructions="test", output=OutputConfig(output_file="out.txt"))
    started_inner = asyncio.Event()
    release_inner = threading.Event()
    outer_ready = asyncio.Event()
    writes = []
    submissions = []
    before_outer_save = []
    loop = asyncio.get_running_loop()
    run_in_executor = loop.run_in_executor

    def observe_submission(*args):
        submissions.append(1)
        return run_in_executor(*args)

    def write(output):
        if output == "inner":
            loop.call_soon_threadsafe(started_inner.set)
            assert release_inner.wait(timeout=5)
        writes.append(output)

    async def respond(prompt, **kwargs):
        if prompt == "outer":
            inner = asyncio.create_task(agent.astart("inner"))
            await asyncio.wait_for(started_inner.wait(), timeout=5)
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(inner, timeout=0.01)
            before_outer_save.append(len(submissions))
            outer_ready.set()
        return prompt

    monkeypatch.setattr(loop, "run_in_executor", observe_submission)
    monkeypatch.setattr(agent, "_achat_impl", respond)
    monkeypatch.setattr(agent, "_save_output_to_file", write)
    outer = asyncio.create_task(agent.astart("outer"))
    try:
        await asyncio.wait_for(outer_ready.wait(), timeout=5)
        assert len(submissions) == before_outer_save[0]
    finally:
        release_inner.set()
        assert await asyncio.wait_for(outer, timeout=5) == "outer"

    assert writes == ["inner", "outer"]


@pytest.mark.asyncio
async def test_copy_can_run_while_source_persists_output(monkeypatch):
    agent = Agent(instructions="test", output=OutputConfig(output_file="out.txt"))
    writing = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    async def respond(prompt, **kwargs):
        return prompt

    def save(output):
        loop.call_soon_threadsafe(writing.set)
        assert release.wait(timeout=5)

    monkeypatch.setattr(agent, "_achat_impl", respond)
    monkeypatch.setattr(agent, "_save_output_to_file", save)
    source = asyncio.create_task(agent.astart("source"))
    try:
        await asyncio.wait_for(writing.wait(), timeout=5)
        clone = copy.deepcopy(agent)
        assert "_turn_persist_owners" not in clone.__dict__
        assert await asyncio.wait_for(clone.achat("clone"), timeout=1) == "clone"
    finally:
        release.set()
        assert await asyncio.wait_for(source, timeout=5) == "source"


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [None, 5])
async def test_async_outcome_keeps_the_first_turns_stop_reason(monkeypatch, timeout):
    agent = Agent(instructions="test", memory=MemoryConfig(auto_save="test-session"), output="silent")
    writing = asyncio.Event()
    release = threading.Event()
    second_waiting = asyncio.Event()
    loop = asyncio.get_running_loop()

    async def complete_turn(prompt, **kwargs):
        agent._last_stop_reason = "refused" if prompt == "first" else "completed"
        return prompt

    def save():
        loop.call_soon_threadsafe(writing.set)
        assert release.wait(timeout=5)

    async def next_turn():
        second_waiting.set()
        return await agent.achat("second")

    monkeypatch.setattr(agent, "_achat_impl", complete_turn)
    monkeypatch.setattr(agent, "_auto_save_session", save)
    first = asyncio.create_task(agent.astart("first", return_outcome=True, timeout=timeout))
    tasks = [first]
    try:
        await asyncio.wait_for(writing.wait(), timeout=5)
        tasks.append(asyncio.create_task(next_turn()))
        await asyncio.wait_for(second_waiting.wait(), timeout=5)
    finally:
        release.set()
        results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=5)

    outcome, second = results
    assert (outcome.reason, outcome.output, second) == ("refused", "first", "second")


@pytest.mark.asyncio
async def test_cancel_before_persistence_does_not_save(monkeypatch):
    agent, saves = _agent(monkeypatch)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def blocked(prompt, **kwargs):
        entered.set()
        await release.wait()
        return "reply"

    monkeypatch.setattr(agent, "achat", blocked)
    task = asyncio.create_task(agent.arun("hi"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        task.cancel()
        done, _ = await asyncio.wait({task}, timeout=0.5)
        assert task in done, "cancellation stayed pending before the write"
        assert task.cancelled()
        release.set()
        owners = [
            item for item in asyncio.all_tasks()
            if item.get_name() == _TURN_PERSIST_OWNER
        ]
        if owners:
            await asyncio.wait(owners, timeout=0.5)
        assert saves == []
    finally:
        release.set()

    async def ok(prompt, **kwargs):
        return "next"

    monkeypatch.setattr(agent, "achat", ok)
    assert await asyncio.wait_for(agent.arun("next"), timeout=2) == "next"
    assert saves == [1]


@pytest.mark.asyncio
async def test_enclosing_timeout_during_persistence_returns_before_the_write(
    monkeypatch, tmp_path,
):
    memory = MemoryConfig(history=True, auto_save="test-session")
    agent = Agent(instructions="test", memory=memory, output="silent")
    prompts = []
    first_write = asyncio.Event()
    release_write = threading.Event()
    loop = asyncio.get_running_loop()

    async def complete_turn(prompt, **kwargs):
        prompts.append(prompt)
        result = f"reply to {prompt}"
        agent._append_to_chat_history({"role": "user", "content": prompt})
        agent._append_to_chat_history({"role": "assistant", "content": result})
        return result

    def wait_before_first_write(*args):
        if not first_write.is_set():
            loop.call_soon_threadsafe(first_write.set)
            assert release_write.wait(timeout=5)
        return writer(*args)

    monkeypatch.setattr(agent, "_achat_impl", complete_turn)
    agent._session_store = DefaultSessionStore(session_dir=str(tmp_path / "sessions"))
    writer = agent._auto_save_session
    monkeypatch.setattr(agent, "_auto_save_session", wait_before_first_write)

    task = asyncio.create_task(agent.arun("first"))
    second = None
    try:
        await asyncio.wait_for(first_write.wait(), timeout=5)
        deadline = asyncio.create_task(asyncio.wait_for(task, timeout=0.01))
        done, _ = await asyncio.wait({deadline}, timeout=1)
        assert deadline in done, "enclosing timeout stayed pending until the write finished"
        with pytest.raises(asyncio.TimeoutError):
            deadline.result()
        second = asyncio.create_task(agent.arun("second"))
        await asyncio.sleep(0.05)
        assert prompts == ["first"]
    finally:
        release_write.set()
        if second is not None:
            await asyncio.wait_for(second, timeout=5)
        elif not task.done():
            task.cancel()
            await asyncio.wait({task})

    history = agent._session_store.get_chat_history("test-session")
    assert [message["content"] for message in history] == [
        "first", "reply to first", "second", "reply to second",
    ]


@pytest.mark.asyncio
async def test_shutdown_cancel_keeps_the_turn_lock_until_the_write_returns(
    monkeypatch, tmp_path,
):
    memory = MemoryConfig(history=True, auto_save="test-session")
    agent = Agent(instructions="test", memory=memory, output="silent")
    prompts = []
    first_write = asyncio.Event()
    release_write = threading.Event()
    loop = asyncio.get_running_loop()

    async def complete_turn(prompt, **kwargs):
        prompts.append(prompt)
        result = f"reply to {prompt}"
        agent._append_to_chat_history({"role": "user", "content": prompt})
        agent._append_to_chat_history({"role": "assistant", "content": result})
        return result

    def wait_before_first_write(*args):
        if not first_write.is_set():
            loop.call_soon_threadsafe(first_write.set)
            assert release_write.wait(timeout=5)
        return writer(*args)

    monkeypatch.setattr(agent, "_achat_impl", complete_turn)
    agent._session_store = DefaultSessionStore(session_dir=str(tmp_path / "sessions"))
    writer = agent._auto_save_session
    monkeypatch.setattr(agent, "_auto_save_session", wait_before_first_write)

    first = asyncio.create_task(agent.arun("first"))
    second = None
    try:
        await asyncio.wait_for(first_write.wait(), timeout=5)
        first.cancel()
        done, _ = await asyncio.wait({first}, timeout=0.5)
        assert first in done, "cancellation stayed pending until the write finished"
        assert first.cancelled()
        owners = [
            item for item in asyncio.all_tasks()
            if item.get_name() == _TURN_PERSIST_OWNER
        ]
        assert owners, "same-loop persist owner was not running"
        for owner in owners:
            owner.cancel()
        second = asyncio.create_task(agent.arun("second"))
        await asyncio.sleep(0.05)
        assert prompts == ["first"]
        assert not second.done()
    finally:
        release_write.set()
        pending = [first]
        if second is not None:
            pending.append(second)
        await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), timeout=5)

    assert second is not None
    assert second.result() == "reply to second"
    history = agent._session_store.get_chat_history("test-session")
    assert [message["content"] for message in history] == [
        "first", "reply to first", "second", "reply to second",
    ]


@pytest.mark.asyncio
async def test_cancel_all_tasks_keeps_the_turn_lock_until_the_write_returns(
    monkeypatch, tmp_path,
):
    # asyncio.run cancels every task on the way out, not only the owner.
    memory = MemoryConfig(history=True, auto_save="test-session")
    agent = Agent(instructions="test", memory=memory, output="silent")
    prompts = []
    first_write = asyncio.Event()
    release_write = threading.Event()
    loop = asyncio.get_running_loop()

    async def complete_turn(prompt, **kwargs):
        prompts.append(prompt)
        result = f"reply to {prompt}"
        agent._append_to_chat_history({"role": "user", "content": prompt})
        agent._append_to_chat_history({"role": "assistant", "content": result})
        return result

    def wait_before_first_write(*args):
        if not first_write.is_set():
            loop.call_soon_threadsafe(first_write.set)
            assert release_write.wait(timeout=5)
        return writer(*args)

    monkeypatch.setattr(agent, "_achat_impl", complete_turn)
    agent._session_store = DefaultSessionStore(session_dir=str(tmp_path / "sessions"))
    writer = agent._auto_save_session
    monkeypatch.setattr(agent, "_auto_save_session", wait_before_first_write)

    first = asyncio.create_task(agent.arun("first"))
    second = None
    try:
        await asyncio.wait_for(first_write.wait(), timeout=5)
        current = asyncio.current_task()
        others = [item for item in asyncio.all_tasks() if item is not current]
        assert any(item.get_name() == _TURN_PERSIST_OWNER for item in others)
        for item in others:
            item.cancel()
        await asyncio.sleep(0.2)
        assert _loop_lock(agent).locked(), (
            "turn lock dropped while the write was still running"
        )
        second = asyncio.create_task(agent.arun("second"))
        await asyncio.sleep(0.05)
        assert prompts == ["first"]
        assert not second.done()
    finally:
        release_write.set()
        pending = [first]
        if second is not None:
            pending.append(second)
        await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), timeout=5)

    assert second is not None
    assert second.result() == "reply to second"
    history = agent._session_store.get_chat_history("test-session")
    assert [message["content"] for message in history] == [
        "first", "reply to first", "second", "reply to second",
    ]


def test_llm_error_with_auto_save_is_not_a_persistence_warning(monkeypatch, caplog):
    agent, saves = _agent(monkeypatch)

    async def fail(prompt, **kwargs):
        raise RuntimeError("llm down")

    monkeypatch.setattr(agent, "achat", fail)
    with caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError, match="llm down"):
            asyncio.run(agent.arun("hi"))

    assert saves == []
    assert "async turn persistence failed" not in caplog.text


@pytest.mark.asyncio
async def test_write_error_after_the_caller_leaves_is_logged(monkeypatch, caplog):
    agent, _ = _agent(monkeypatch)
    paused = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    def fail_write():
        loop.call_soon_threadsafe(paused.set)
        assert release.wait(timeout=5)
        raise RuntimeError("disk full")

    monkeypatch.setattr(agent, "_auto_save_session", fail_write)
    task = asyncio.create_task(agent.arun("hi"))
    try:
        await asyncio.wait_for(paused.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=0.5)
        owners = [
            item for item in asyncio.all_tasks()
            if item.get_name() == _TURN_PERSIST_OWNER
        ]
        assert owners, "same-loop persist owner was not running"
        release.set()
        with caplog.at_level(logging.WARNING):
            _done, pending = await asyncio.wait(owners, timeout=5)
        assert not pending
    finally:
        release.set()

    assert "async turn persistence failed" in caplog.text
    assert "disk full" in caplog.text
