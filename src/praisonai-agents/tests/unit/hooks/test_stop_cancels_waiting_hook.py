"""A stopped turn does not wait for a command hook that gates a tool (PY-B26)."""
import asyncio
import os
import threading
import time

import pytest

from praisonaiagents import Agent, tool
from praisonaiagents.agent.interrupt import InterruptController
from praisonaiagents.hooks import HookEvent, HookRegistry
from praisonaiagents.model_harness import ScriptedModel


@pytest.mark.skipif("os.name != 'posix'")
@pytest.mark.parametrize("run", [
    lambda agent: agent.chat("go"),
    lambda agent: asyncio.run(agent.achat("go")),
])
def test_stop_cancels_a_waiting_command_hook_and_the_tool_does_not_run(run, tmp_path):
    ran = []

    @tool
    def act() -> str:
        """Act."""
        ran.append(1)
        return "done"

    began = tmp_path / "hook-began"  # holds the hook's process id
    registry = HookRegistry()
    registry.register_command(HookEvent.BEFORE_TOOL, f"echo $$ > {began}.tmp; mv {began}.tmp {began}; exec sleep 20")
    stop = InterruptController()
    model = ScriptedModel([ScriptedModel.tool_call("act"), "answer"])
    agent = Agent(instructions="x", llm=model, tools=[act], hooks=registry,
                  interrupt_controller=stop, output="silent")

    asked = []

    def stop_once_the_hook_runs():
        while not began.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        asked.append(time.monotonic())
        stop.request("user")

    deadline = time.monotonic() + 30
    threading.Thread(target=stop_once_the_hook_runs, daemon=True).start()
    run(agent)

    assert time.monotonic() - asked[0] < 15  # the hook has 20 seconds still to run
    assert not ran
    assert _ends(int(began.read_text()), asked[0] + 15)  # stopped, not left to run on


def _ends(pid, deadline):
    """Whether the process is gone by ``deadline``, before its 20 seconds are up."""
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


class _StopToken:
    """Minimal stop token matching ``_TurnCancelToken.is_set()``."""

    def __init__(self, initially_set: bool = False):
        self._set = initially_set

    def set(self) -> None:
        self._set = True

    def is_set(self) -> bool:
        return self._set


def _make_before_tool_input():
    from praisonaiagents.hooks import BeforeToolInput

    return BeforeToolInput(
        session_id="s1",
        cwd=os.getcwd(),
        event_name=HookEvent.BEFORE_TOOL,
        timestamp="0",
        agent_name="agent",
        tool_name="act",
        tool_input={},
    )


def _make_after_tool_input():
    from praisonaiagents.hooks import AfterToolInput

    return AfterToolInput(
        session_id="s1",
        cwd=os.getcwd(),
        event_name=HookEvent.AFTER_TOOL,
        timestamp="0",
        agent_name="agent",
        tool_name="act",
        tool_input={},
        tool_output="ok",
    )


class _StubProcess:
    """Deterministic stand-in for an ``asyncio.subprocess.Process``."""

    def __init__(self, communicate_fn, returncode=0):
        self.pid = 999999
        self.returncode = returncode
        self.stdin = None
        self.stdout = None
        self.stderr = None
        self._communicate_fn = communicate_fn
        self.communicate_called = False

    async def communicate(self, input=None):
        self.communicate_called = True
        return await self._communicate_fn(input)


@pytest.mark.asyncio
async def test_before_command_hook_fails_closed_when_stop_lands_during_spawn(monkeypatch):
    """Race 1: /stop lands while ``create_subprocess_shell`` is in flight."""
    from contextlib import nullcontext
    from praisonaiagents.agent.tool_execution import _active_turn_cancel
    from praisonaiagents.hooks import HookRunner
    from praisonaiagents.hooks import runner as runner_mod

    token = _StopToken(initially_set=False)
    spawning = asyncio.Event()
    stop_applied = asyncio.Event()
    ended_processes = []

    async def allow_communicate(_input):
        return (b'{"decision": "allow"}', b"")

    stub = _StubProcess(allow_communicate, returncode=0)

    async def slow_spawn(*args, **kwargs):
        spawning.set()
        await stop_applied.wait()
        return stub

    async def fake_end_async_process(proc):
        ended_processes.append(proc)

    monkeypatch.setattr(asyncio, "create_subprocess_shell", slow_spawn)
    monkeypatch.setattr(runner_mod, "ends_with_program", lambda proc: nullcontext())
    monkeypatch.setattr(runner_mod, "end_async_process", fake_end_async_process)

    registry = HookRegistry()
    registry.register_command(HookEvent.BEFORE_TOOL, "echo allow")
    runner = HookRunner(registry)

    async def trigger_stop():
        await spawning.wait()
        token.set()
        stop_applied.set()

    bound = _active_turn_cancel.set((object(), token))
    try:
        stopper = asyncio.create_task(trigger_stop())
        results = await runner.execute(HookEvent.BEFORE_TOOL, _make_before_tool_input(), target="act")
        await stopper
    finally:
        _active_turn_cancel.reset(bound)

    assert len(results) == 1
    assert results[0].success is False
    assert results[0].output is not None
    assert results[0].output.decision == "deny"
    assert runner.is_blocked(results) is True
    assert stub.communicate_called is False
    assert ended_processes == [stub]


@pytest.mark.asyncio
async def test_before_command_hook_fails_closed_when_already_stopped_before_spawn(monkeypatch):
    """Race 1b: /stop is already set before a ``before_*`` command hook starts."""
    from praisonaiagents.agent.tool_execution import _active_turn_cancel
    from praisonaiagents.hooks import HookRunner
    from praisonaiagents.hooks.runner import _TurnStopped, _until_turn_stops

    token = _StopToken(initially_set=True)
    spawn_called = False

    async def fail_if_spawned(*args, **kwargs):
        nonlocal spawn_called
        spawn_called = True
        raise AssertionError("subprocess should not be spawned after /stop")

    monkeypatch.setattr(asyncio, "create_subprocess_shell", fail_if_spawned)

    registry = HookRegistry()
    registry.register_command(HookEvent.BEFORE_TOOL, "echo allow")
    runner = HookRunner(registry)

    bound = _active_turn_cancel.set((object(), token))
    try:
        results = await runner.execute(HookEvent.BEFORE_TOOL, _make_before_tool_input(), target="act")

        work_started = False

        async def work():
            nonlocal work_started
            work_started = True
            return "allow"

        with pytest.raises(_TurnStopped):
            await _until_turn_stops(work(), HookEvent.BEFORE_TOOL)
    finally:
        _active_turn_cancel.reset(bound)

    assert spawn_called is False
    assert work_started is False
    assert len(results) == 1
    assert results[0].success is False
    assert results[0].output is not None
    assert results[0].output.decision == "deny"
    assert runner.is_blocked(results) is True


@pytest.mark.asyncio
async def test_before_command_hook_fails_closed_when_stop_lands_at_completion(monkeypatch):
    """Race 2: /stop lands right as an async ``before_*`` command hook finishes."""
    from contextlib import nullcontext
    from praisonaiagents.agent.tool_execution import _active_turn_cancel
    from praisonaiagents.hooks import HookRunner
    from praisonaiagents.hooks import runner as runner_mod

    token = _StopToken(initially_set=False)
    hook_entered = asyncio.Event()
    release_hook = asyncio.Event()
    ended_processes = []

    async def racing_communicate(_input):
        hook_entered.set()
        await release_hook.wait()
        # /stop lands right as communicate() finishes returning an "allow" verdict.
        token.set()
        return (b'{"decision": "allow"}', b"")

    stub = _StubProcess(racing_communicate, returncode=0)

    async def spawn_stub(*args, **kwargs):
        return stub

    async def fake_end_async_process(proc):
        ended_processes.append(proc)

    monkeypatch.setattr(asyncio, "create_subprocess_shell", spawn_stub)
    monkeypatch.setattr(runner_mod, "ends_with_program", lambda proc: nullcontext())
    monkeypatch.setattr(runner_mod, "end_async_process", fake_end_async_process)

    registry = HookRegistry()
    registry.register_command(HookEvent.BEFORE_TOOL, "echo allow")
    runner = HookRunner(registry)

    async def release_once_waiting():
        await hook_entered.wait()
        release_hook.set()

    bound = _active_turn_cancel.set((object(), token))
    try:
        releaser = asyncio.create_task(release_once_waiting())
        results = await runner.execute(HookEvent.BEFORE_TOOL, _make_before_tool_input(), target="act")
        await releaser
    finally:
        _active_turn_cancel.reset(bound)

    assert stub.communicate_called is True
    assert len(results) == 1
    assert results[0].success is False
    assert results[0].output is not None
    assert results[0].output.decision == "deny"
    assert runner.is_blocked(results) is True
    assert ended_processes == [stub]


@pytest.mark.asyncio
async def test_after_command_hook_still_runs_when_stop_token_is_already_set():
    """Cleanup/audit ``after_*`` hooks run to completion even after /stop."""
    import shlex
    import sys
    from praisonaiagents.agent.tool_execution import _active_turn_cancel
    from praisonaiagents.hooks import HookRunner

    token = _StopToken(initially_set=True)
    registry = HookRegistry()
    executable = f'"{sys.executable}"' if sys.platform == "win32" else shlex.quote(sys.executable)
    registry.register_command(
        HookEvent.AFTER_TOOL,
        f'{executable} -c "import json; print(json.dumps({{\'decision\': \'allow\'}}))"',
    )
    runner = HookRunner(registry)

    bound = _active_turn_cancel.set((object(), token))
    try:
        results = await runner.execute(HookEvent.AFTER_TOOL, _make_after_tool_input(), target="act")
    finally:
        _active_turn_cancel.reset(bound)

    assert len(results) == 1
    assert results[0].success is True
    assert results[0].output is not None
    assert results[0].output.decision == "allow"
    assert runner.is_blocked(results) is False


@pytest.mark.asyncio
async def test_before_command_hook_fails_closed_when_sync_step_is_left_behind(monkeypatch):
    """Abandoned sync-turn step (``left_behind()``) fails closed on ``before_*`` hooks."""
    from praisonaiagents.hooks import HookRunner
    from praisonaiagents.utils.turn_limit import _left

    abandoned = threading.Event()
    abandoned.set()
    spawn_called = False

    async def fail_if_spawned(*args, **kwargs):
        nonlocal spawn_called
        spawn_called = True
        raise AssertionError("subprocess should not be spawned for an abandoned step")

    monkeypatch.setattr(asyncio, "create_subprocess_shell", fail_if_spawned)

    registry = HookRegistry()
    registry.register_command(HookEvent.BEFORE_TOOL, "echo allow")
    runner = HookRunner(registry)

    bound = _left.set(abandoned)
    try:
        results = await runner.execute(HookEvent.BEFORE_TOOL, _make_before_tool_input(), target="act")
    finally:
        _left.reset(bound)

    assert spawn_called is False
    assert len(results) == 1
    assert results[0].success is False
    assert results[0].output is not None
    assert results[0].output.decision == "deny"
    assert runner.is_blocked(results) is True
