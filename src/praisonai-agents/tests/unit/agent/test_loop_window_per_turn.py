"""The tool-loop detector counts identical calls per turn, or per autonomous run (#8392).

A long conversation used to lose a tool after its 19th identical call, because one
window lived as long as the Agent. ``litellm`` is stubbed; nothing leaves the machine.
"""

import asyncio
import contextvars
from collections import Counter

import pytest

pytest.importorskip("litellm")

from praisonaiagents import Agent  # noqa: E402
from praisonaiagents.agent import chat_mixin, loop_detection  # noqa: E402
from praisonaiagents.agent.tool_execution import leave_turn  # noqa: E402
from praisonaiagents.approval import get_approval_registry  # noqa: E402
from praisonaiagents.escalation.loop_guard import LoopGuard, LoopGuardConfig  # noqa: E402

USAGE = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    # Agent caches its env-derived default model per process.
    monkeypatch.setattr(Agent, "_default_model", None)
    monkeypatch.setattr(Agent, "_default_model_checked", False)
    # Nobody can answer the ``__doom_loop__`` prompt, so a critical loop is refused.
    monkeypatch.setattr(Agent, "_is_interactive_session", staticmethod(lambda: False))
    get_approval_registry().clear_approved()
    yield
    get_approval_registry().clear_approved()


@pytest.fixture
def script(monkeypatch):
    """Let the model call ``get_menu`` *calls* times in each turn, then answer.

    Replies are counted per user prompt, so overlapping turns with different
    prompts each follow their own script. With *overlap*, no turn gets a reply
    before that many turns have asked.
    """
    # Import here, not at module level: other tests evict ``litellm`` from sys.modules.
    import litellm

    def install(calls, overlap=0):
        asked, everyone = Counter(), None

        def reply(*args, **kwargs):
            prompt = [m["content"] for m in kwargs["messages"] if m["role"] == "user"][-1]
            step = asked[prompt]
            asked[prompt] += 1
            message = {"role": "assistant", "content": f"Reply number {step}."}
            wants_tool = step % (calls + 1) < calls
            if wants_tool:
                message = {"role": "assistant", "content": None, "tool_calls": [{
                    "id": f"call_{sum(asked.values())}", "type": "function",
                    "function": {"name": "get_menu", "arguments": "{}"}}]}
            return litellm.ModelResponse(model="groq/llama3", usage=USAGE, choices=[{
                "index": 0, "message": message,
                "finish_reason": "tool_calls" if wants_tool else "stop"}])

        async def areply(*args, **kwargs):
            nonlocal everyone
            response = reply(*args, **kwargs)
            if overlap:
                everyone = everyone or asyncio.Event()
                if len(asked) >= overlap:
                    everyone.set()
                await asyncio.wait_for(everyone.wait(), 10)
            return response

        monkeypatch.setattr(litellm, "completion", reply)
        monkeypatch.setattr(litellm, "acompletion", areply)
        return asked

    return install


def _agent(critical=None, **kwargs):
    """An agent and the list that grows each time its tool really runs."""
    ran = []

    def get_menu() -> str:
        """Return today's menu."""
        ran.append(1)
        return "soup"

    agent = Agent(name="waiter", instructions="x", llm="groq/llama3", tools=[get_menu], output="silent", **kwargs)
    agent._loop_guard = LoopGuard(LoopGuardConfig(enabled=False))  # test the detector only
    if critical is not None:
        agent._ensure_loop_detector()[1].critical_threshold = critical
    return agent, ran


def _run_turns(agent, mode, turns):
    if mode == "sync":
        return [agent.chat("menu?") for _ in range(turns)]

    async def main():
        return [await agent.achat("menu?") for _ in range(turns)]

    return asyncio.run(main())


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_one_identical_call_per_turn_is_never_a_loop(script, mode):
    asked = script(calls=1)
    agent, ran = _agent()
    replies = _run_turns(agent, mode, 25)
    assert all(replies)
    assert asked["menu?"] == 50  # 25 turns of a tool call and an answer
    assert len(ran) == 25


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_a_loop_inside_one_turn_is_still_stopped(script, mode):
    asked = script(calls=8)
    agent, ran = _agent(critical=5)
    assert all(_run_turns(agent, mode, 1))
    assert asked["menu?"] == 9  # the model did ask for all 8 calls
    assert len(ran) == 4


@pytest.mark.parametrize("clear_context", [False, True])
def test_a_loop_across_the_iterations_of_one_run_is_still_stopped(script, clear_context):
    script(calls=1)
    # The high threshold keeps the separate per-iteration doom loop tracker out of the way.
    agent, ran = _agent(critical=5, autonomy={"doom_loop_threshold": 50})

    def run():
        result = asyncio.run(agent.run_autonomous_async(
            "menu?", max_iterations=8, completion_promise="DONE", clear_context=clear_context))
        assert (result.completion_reason, result.iterations) == ("max_iterations", 8)

    run()
    assert len(ran) == 4
    run()  # a new run starts with an empty window
    assert len(ran) == 8


def test_overlapping_turns_do_not_add_up(script):
    asked = script(calls=3, overlap=2)
    agent, ran = _agent(critical=5)

    async def main():
        # Overlap on purpose: call past the per-agent turn lock (X-18) to test per-turn isolation.
        achat = type(agent).achat.__wrapped__
        return await asyncio.gather(achat(agent, "A"), achat(agent, "B"))

    assert all(asyncio.run(main()))
    assert asked == {"A": 4, "B": 4}
    assert len(ran) == 6


def test_each_stream_has_its_own_window(monkeypatch):
    agent, _ = _agent()
    windows = []

    def fake_impl(prompt, **kwargs):
        history, config = agent._ensure_loop_detector()
        loop_detection.record_tool_call(history, "get_menu", {}, config)
        windows.append(history)
        yield prompt

    monkeypatch.setattr(agent, "_start_stream_impl", fake_impl)
    assert list(agent._start_stream("a")) == ["a"]
    assert list(agent._start_stream("b")) == ["b"]
    assert [len(window) for window in windows] == [1, 1]
    assert agent._ensure_loop_detector()[0] == []  # outside a turn: the agent's own window


def test_a_run_shares_its_window_with_its_own_agent_only():
    agent, other = _agent()[0], _agent()[0]
    window = []
    with chat_mixin._loop_window_scope(agent, window):
        for owner, shared in ((agent, True), (other, False)):
            turn = chat_mixin._enter_turn(owner, None)
            try:
                assert (owner._ensure_loop_detector()[0] is window) is shared
            finally:
                chat_mixin._exit_turn(owner, turn)
    turn = chat_mixin._enter_turn(agent, None)
    try:
        assert agent._ensure_loop_detector()[0] is not window  # the run is over
    finally:
        chat_mixin._exit_turn(agent, turn)


def test_background_work_leaves_the_window_of_the_run_that_started_it():
    agent, _ = _agent()
    window = []

    def job():
        leave_turn()  # as the background runner does first
        turn = chat_mixin._enter_turn(agent, None)
        try:
            return agent._ensure_loop_detector()[0]
        finally:
            chat_mixin._exit_turn(agent, turn)

    with chat_mixin._loop_window_scope(agent, window):
        assert contextvars.copy_context().run(job) is not window
        assert chat_mixin._new_loop_window(agent) is window  # the run itself keeps it
