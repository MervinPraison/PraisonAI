"""A handoff that times out after its target began is reported once: the target may have run tools."""
import asyncio
import gc
import threading
import weakref

import pytest
from pydantic import BaseModel

from praisonaiagents import Agent
from praisonaiagents.agent.handoff import Handoff, HandoffConfig, TypedHandoff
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
