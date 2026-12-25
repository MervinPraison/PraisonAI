"""A handoff that times out after its target began is reported once: the target may have run tools."""
import asyncio
import concurrent.futures
import gc
import threading
import weakref
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from praisonaiagents import Agent
from praisonaiagents.agent import turn_lock
from praisonaiagents.agent.handoff import Handoff, HandoffConfig, TypedHandoff, _wait_for_handoff
from praisonaiagents.errors import HandoffTimeoutError
from praisonaiagents.model_harness import ScriptedModel

LIMIT = 1
modes = pytest.mark.parametrize("mode", ["chat", "achat"])


@pytest.fixture
def release(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    event = threading.Event()
    gc.disable()  # a full collection can take as long as LIMIT
    yield event
    gc.enable()
    event.set()


def _run(agent, mode):
    return agent.chat("go") if mode == "chat" else asyncio.run(agent.achat("go"))


def _source(tool, on_done=lambda: None, **options):
    """An agent that calls ``tool`` once, then answers "done"."""
    def script(request):
        if not request.tool_results:
            return ScriptedModel.tool_call(tool, {})
        on_done()
        return "done"

    return Agent(name="source", instructions="x", llm=ScriptedModel([script] * 2), **options)


@pytest.mark.parametrize("kind,mode", [
    ("handoff", "chat"), ("handoff", "achat"), ("function", "chat"), ("async function", "achat")])
def test_a_target_that_ran_a_tool_is_not_run_again(release, kind, mode):
    charged = []

    def charge():
        """Charge the card."""
        charged.append(1)
        release.wait(5)
        return "charged"

    target = Agent(name="target", instructions="x", tools=[charge], llm=ScriptedModel(
        [lambda request: "late" if request.tool_results else ScriptedModel.tool_call("charge", {})] * 6))
    config = HandoffConfig(timeout_seconds=LIMIT)

    def ask():
        """Ask the target."""
        return source.handoff_to(target, "go", config=config).response

    async def ask_async():
        """Ask the target."""
        return (await source.handoff_to_async(target, "go", config=config)).response

    ask_async.__name__ = "ask"
    if kind == "handoff":
        edge = Handoff(target, config=config)
        source = _source(edge.tool_name, release.set, tools=[charge], handoffs=[edge])
    else:
        source = _source("ask", release.set, tools=[charge, ask if kind == "function" else ask_async])
    assert _run(source, mode) == "done"
    assert len(charged) == 1
    assert "timed out" in str(source.llm_instance.requests[-1].tool_results)


@modes
def test_a_handoff_that_never_reached_its_target_is_still_retried(release, mode):
    """The only slot is taken: nothing ran, so trying again is safe."""
    prompts, busy = [], threading.Event()
    target = Agent(name="target", instructions="x", llm=ScriptedModel(["unused"]))

    def chat(prompt, **kwargs):
        prompts.append(prompt)
        if len(prompts) == 1:
            busy.set()
            release.wait(5)
        return "late"

    target.chat = chat
    edge = Handoff(target, config=HandoffConfig(timeout_seconds=LIMIT, max_concurrent=1))
    other = Agent(name="other", instructions="x", llm=ScriptedModel(["unused"]))

    def take_the_slot():
        with pytest.raises(HandoffTimeoutError) as error:
            edge.execute_programmatic(other, "first")
        assert error.value.target_started

    holder = threading.Thread(target=take_the_slot, daemon=True)
    holder.start()
    assert busy.wait(5)
    source, waits = _source(edge.tool_name, handoffs=[edge]), []
    limited = edge._run_with_limits

    def counted(*args):
        waits.append(1)
        if len(waits) == 2:  # the retry finds the slot free
            release.set()
        return limited(*args)

    edge._run_with_limits = counted
    assert _run(source, mode) == "done"
    assert len(waits) == len(prompts) == 2
    assert "late" in str(source.llm_instance.requests[-1].tool_results)
    holder.join(5)


class Payload(BaseModel):
    task: str


@pytest.mark.parametrize("reached", [True, False])
@pytest.mark.parametrize("typed", [True, False])
def test_an_async_timeout_says_whether_the_target_began(release, typed, reached):
    target = Agent(name="target", instructions="x", llm=ScriptedModel(["unused"]))
    source = Agent(name="source", instructions="x", llm=ScriptedModel(["unused"]))

    async def achat(prompt, **kwargs):
        await asyncio.sleep(5)

    target.achat = achat
    config = HandoffConfig(timeout_seconds=LIMIT)
    edge = TypedHandoff(target, Payload, config=config) if typed else Handoff(target, config=config)

    async def main():
        call = edge.execute_async(source, Payload(task="go") if typed else "go")
        with pytest.raises(HandoffTimeoutError) as error:
            if reached:
                await call
            else:
                async with edge._seed_target_history_async(None):  # another handoff has the target
                    await asyncio.create_task(call)
        return error.value

    error = asyncio.run(main())
    assert error.target_started is reached
    assert error.is_retryable  # the caller may still decide to try again


@pytest.mark.parametrize("typed", [True, False])
@pytest.mark.parametrize(
    "timeout, after_deadline",
    [(LIMIT, True), (LIMIT, False), (0, False)],
    ids=["during-deadline-cancellation", "before-deadline", "without-deadline"],
)
def test_async_handoff_distinguishes_target_and_deadline_timeouts(release, typed, timeout, after_deadline):
    from praisonaiagents.agent.tool_execution import _raised_retry_verdict

    target = Agent(name="target", instructions="x", llm=ScriptedModel(["unused"]))
    source = Agent(name="source", instructions="x", llm=ScriptedModel(["unused"]))

    async def achat(prompt, **kwargs):
        if after_deadline:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                raise asyncio.TimeoutError("target transport timed out during cancellation")
        raise asyncio.TimeoutError("target transport timed out before handoff deadline")

    target.achat = achat
    config = HandoffConfig(timeout_seconds=timeout)
    edge = TypedHandoff(target, Payload, config=config) if typed else Handoff(target, config=config)

    with pytest.raises(HandoffTimeoutError) as error:
        asyncio.run(edge.execute_async(source, Payload(task="go") if typed else "go"))
    assert error.value.target_started is after_deadline
    assert _raised_retry_verdict(error.value) is (None if after_deadline else True)


@pytest.mark.parametrize("typed", [True, False])
def test_async_handoff_does_not_retry_a_started_sync_fallback(release, typed):
    from praisonaiagents.agent.tool_execution import _raised_retry_verdict

    target = Agent(name="target", instructions="x", llm=ScriptedModel(["unused"]))
    source = Agent(name="source", instructions="x", llm=ScriptedModel(["unused"]))
    started = threading.Event()

    def chat(prompt, **kwargs):
        started.set()
        release.wait(10)
        return "late"

    target.achat = None
    target.chat = chat
    config = HandoffConfig(timeout_seconds=LIMIT)
    edge = TypedHandoff(target, Payload, config=config) if typed else Handoff(target, config=config)

    async def main():
        try:
            with pytest.raises(HandoffTimeoutError) as error:
                await edge.execute_async(source, Payload(task="go") if typed else "go")
            assert started.is_set()
            assert error.value.target_started
            assert _raised_retry_verdict(error.value) is None
        finally:
            release.set()

    asyncio.run(main())


@pytest.mark.parametrize("ran_a_tool", [True, False])
def test_waiting_for_a_busy_target_is_not_its_turn(release, ran_a_tool):
    """The target answers somebody else, or it has run a tool that waits for a busy agent."""
    busy, charged = threading.Event(), []

    def own_turn(request):
        busy.set()
        release.wait(10)
        return "own"

    def work():
        """Work with the third agent."""
        charged.append(1)
        return third.chat("nested")

    third = Agent(name="third", instructions="x", llm=ScriptedModel([own_turn, "later"]))
    script = [ScriptedModel.tool_call("work", {}), "late"] if ran_a_tool else [own_turn, "late"]
    target = Agent(name="target", instructions="x", tools=[work], llm=ScriptedModel(script))
    holder = threading.Thread(target=(third if ran_a_tool else target).chat, args=("own",), daemon=True)
    holder.start()
    assert busy.wait(5)
    source = Agent(name="source", instructions="x", tools=[work], llm=ScriptedModel(["unused"]))
    with pytest.raises(HandoffTimeoutError) as error:
        Handoff(target, config=HandoffConfig(timeout_seconds=LIMIT)).execute_programmatic(source, "go")
    release.set()
    holder.join(5)
    assert error.value.target_started is ran_a_tool
    assert len(charged) == ran_a_tool


@pytest.mark.parametrize("typed", [True, False])
@pytest.mark.parametrize("limit", [0, 60])
def test_a_timeout_error_of_the_target_itself_is_still_retried(release, typed, limit):
    async def achat(prompt, **kwargs):
        prompts.append(prompt)
        raise asyncio.TimeoutError("the model did not answer")

    prompts = []
    target = Agent(name="target", instructions="x", llm=ScriptedModel(["unused"]))
    target.achat = achat
    config = HandoffConfig(timeout_seconds=limit)
    edge = TypedHandoff(target, Payload, config=config) if typed else Handoff(target, config=config)

    async def ask():
        """Ask the target."""
        return (await edge.execute_async(source, Payload(task="go") if typed else "go")).response

    source = _source("ask", tools=[ask])
    assert _run(source, "achat") == "done"
    assert len(prompts) == 3


def test_an_ended_turn_is_freed_at_once(release):
    from praisonaiagents.agent.turn_lock import _Turn

    turn = _Turn()
    gone = weakref.ref(turn)
    del turn
    assert gone() is None


@pytest.mark.parametrize("reentrant", [False, True])
def test_only_the_first_turn_of_a_target_can_wait_without_having_begun(release, reentrant):
    """The target has run a tool. That its next agent is busy does not change this."""
    charged = []

    def charge():
        """Charge the card."""
        charged.append(1)
        return "charged"

    busy = Agent(name="busy", instructions="x", llm=ScriptedModel(["free"] * 4))

    class Two(Agent):
        async def achat(self, prompt, **kwargs):
            await super().achat(prompt, **kwargs)
            return await busy.achat("check it")

    async def outer(prompt="go"):
        """Start the handoff, from inside a turn of the target if it is re-entrant."""
        try:
            await edge.execute_async(source, prompt)
        except HandoffTimeoutError as error:
            errors.append(error)
        return "done"

    errors = []
    target = Two(name="target", instructions="x", tools=[charge], llm=ScriptedModel(
        [lambda request: "x" if request.tool_results else ScriptedModel.tool_call("charge", {})] * 6))
    source = Agent(name="source", instructions="x", tools=[charge], llm=ScriptedModel(["x"]))
    edge = Handoff(target, config=HandoffConfig(timeout_seconds=3 * LIMIT, detect_cycles=False))

    async def main():
        async with turn_lock._loop_lock(busy):
            if reentrant:
                await turn_lock.serial_aturn(lambda self: outer())(target)
            else:
                await outer()

    asyncio.run(main())
    assert charged == [1] and [e.target_started for e in errors] == [True]


def test_a_sync_target_that_waits_for_a_free_worker_has_not_begun(release):
    ran = []
    target = Agent(name="target", instructions="x", llm=ScriptedModel(["unused"]))
    target.achat, target.chat = None, lambda prompt, **kwargs: ran.append(1) or "late"
    edge = Handoff(target, config=HandoffConfig(timeout_seconds=LIMIT))
    source = Agent(name="source", instructions="x", llm=ScriptedModel(["unused"]))

    async def main():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(concurrent.futures.ThreadPoolExecutor(1))
        loop.run_in_executor(None, release.wait, 20)
        try:
            with pytest.raises(HandoffTimeoutError) as error:
                await edge.execute_async(source, "go")
            assert not error.value.target_started and not ran
        finally:
            release.set()

    asyncio.run(main())


def test_a_sync_target_that_queues_for_its_turn_is_not_run_again(release):
    """Its thread cannot be called off: the abandoned attempt runs as soon as the agent is free."""
    busy, charged = threading.Event(), []

    def own_turn(request):
        busy.set()
        release.wait(10)
        return "own"

    def charge(request):
        charged.append(1)
        return "charged"

    target = Agent(name="target", instructions="x", llm=ScriptedModel([own_turn, charge, charge]))
    target.achat = None
    source = Agent(name="source", instructions="x", llm=ScriptedModel(["unused"]))
    edge = Handoff(target, config=HandoffConfig(timeout_seconds=LIMIT))

    async def main():
        own = asyncio.get_running_loop().run_in_executor(None, target.chat, "own")
        while not busy.is_set():
            await asyncio.sleep(0.01)
        try:
            with pytest.raises(HandoffTimeoutError) as error:
                await edge.execute_async(source, "go")
            assert not charged and error.value.target_started
        finally:
            release.set()
        assert await own == "own"

    asyncio.run(main())  # waits for the abandoned thread
    assert charged == [1]


def test_a_second_cancel_does_not_reach_the_targets_cleanup(monkeypatch):
    """Python 3.10 and 3.11 run the target in a task, whose cleanup gives its locks back."""
    monkeypatch.setattr("praisonaiagents.agent.handoff.sys", SimpleNamespace(version_info=(3, 11)))
    cleaned = []

    async def target():
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await finish.wait()
            cleaned.append(1)

    async def main():
        waiting = asyncio.ensure_future(_wait_for_handoff(target(), 0.01))
        await cleaning.wait()
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        finish.set()
        for _ in range(5):
            await asyncio.sleep(0)

    cleaning, finish = asyncio.Event(), asyncio.Event()
    asyncio.run(main())
    assert cleaned == [1]
