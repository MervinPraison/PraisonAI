"""Tests for Claude-Code-grade sub-agent orchestration in ``subagent_tool``."""

from __future__ import annotations

import threading
import time

from praisonaiagents.hooks import (
    HookEvent,
    SubagentStartInput,
    SubagentStopInput,
    add_hook,
    remove_hook,
)
from praisonaiagents.tools.subagent_tool import create_subagent_tool


class _StatefulSteeringAgent:
    """Fake sub-agent supporting live mid-flight ``steer()`` and stateful ``chat()``."""

    def __init__(self, name, tools=None, llm=None, permission_mode=None, message_steering=False):
        self.name = name
        self.tools = tools
        self.llm = llm
        self.permission_mode = permission_mode
        self.message_steering_enabled = bool(message_steering)
        self.steered: list[tuple[str, int]] = []
        self.turns: list[str] = []
        self.started = threading.Event()
        self.release = threading.Event()
        self.interrupted = False

        class _IC:
            def __init__(self, outer):
                self._outer = outer

            def request_interrupt(self, reason=""):
                self._outer.interrupted = True
                self._outer.release.set()

        self.interrupt_controller = _IC(self)

    def steer(self, message: str, priority: int = 5) -> str:
        self.steered.append((message, priority))
        return f"steer_{len(self.steered)}"

    def chat(self, prompt: str) -> str:
        self.turns.append(prompt)
        self.started.set()
        self.release.wait(timeout=5.0)
        return f"{self.name}:turns={len(self.turns)}:steered={len(self.steered)}:last={prompt}"


def test_default_background_and_foreground_override():
    gate = threading.Event()

    class _SlowAgent:
        def __init__(self, name, tools=None, llm=None):
            self.name = name

        def chat(self, prompt):
            gate.wait(timeout=3.0)
            return f"done:{prompt}"

    tool = create_subagent_tool(
        agent_factory=lambda **kw: _SlowAgent(**kw),
        default_background=True,
    )
    assert tool["parameters"]["properties"]["background"]["default"] is True

    bg = tool["function"](task="slow bg work", agent_name="worker")
    assert bg["success"] is True
    assert bg["status"] == "running"
    assert bg["job_id"]

    gate.set()
    collected = tool["result_tool"]["function"](bg["job_id"], wait=True)
    assert collected["success"] is True
    assert collected["status"] == "completed"
    assert "done:slow bg work" in collected["result"]["output"]

    fg = tool["function"](task="inline work", agent_name="worker", background=False)
    assert fg["success"] is True
    assert "done:inline work" in fg["output"]


def test_subagent_start_and_stop_hooks_carry_real_session_and_job_id():
    starts: list[SubagentStartInput] = []
    stops: list[SubagentStopInput] = []

    h1 = add_hook(HookEvent.SUBAGENT_START, lambda data: starts.append(data))
    h2 = add_hook(HookEvent.SUBAGENT_STOP, lambda data: stops.append(data))
    try:
        tool = create_subagent_tool(default_background=True)
        bg = tool["function"](task="hooked bg task", agent_name="auditor", session_id="sess-42")
        tool["result_tool"]["function"](bg["job_id"], wait=True)

        assert len(starts) == 1
        assert len(stops) == 1
        assert isinstance(starts[0], SubagentStartInput)
        assert isinstance(stops[0], SubagentStopInput)
        assert starts[0].session_id == "sess-42"
        assert stops[0].session_id == "sess-42"
        assert starts[0].job_id == bg["job_id"]
        assert stops[0].job_id == bg["job_id"]
        assert starts[0].background is True
        assert stops[0].background is True
        assert starts[0].agent_name == "auditor"
    finally:
        remove_hook(h1)
        remove_hook(h2)


def test_permission_mode_forwarded_to_agent_factory():
    seen: list[dict] = []

    def _factory(name, tools=None, llm=None, permission_mode=None):
        seen.append({"name": name, "permission_mode": permission_mode})

        class _A:
            def chat(self, prompt):
                return f"mode={permission_mode}"

        return _A()

    tool = create_subagent_tool(agent_factory=_factory, default_permission_mode="plan")
    res = tool["function"](task="inspect files", agent_name="planner")
    assert res["success"] is True
    assert seen == [{"name": "planner", "permission_mode": "plan"}]
    assert "mode=plan" in res["output"]


def test_live_midflight_steering_broadcast_and_stateful_resume():
    agents: list[_StatefulSteeringAgent] = []

    def _factory(name, tools=None, llm=None, permission_mode=None, message_steering=False):
        a = _StatefulSteeringAgent(
            name=name,
            tools=tools,
            llm=llm,
            permission_mode=permission_mode,
            message_steering=message_steering,
        )
        agents.append(a)
        return a

    tool = create_subagent_tool(agent_factory=_factory, default_background=True)
    bg = tool["function"](task="initial research", agent_name="researcher")
    jid = bg["job_id"]

    # Wait until the worker thread has created the agent and entered chat()
    deadline = time.monotonic() + 3.0
    while not agents and time.monotonic() < deadline:
        time.sleep(0.01)
    assert agents and agents[0].started.wait(timeout=3.0)
    assert agents[0].message_steering_enabled is True

    # Broadcast steering while running (auto-forwarding user update)
    fwd = tool["steer_active"]("focus only on tests", priority=10)
    assert fwd["success"] is True
    assert fwd["forwarded_count"] == 1
    assert fwd["targets"][0]["delivery"] == "steered"
    assert agents[0].steered == [("focus only on tests", 10)]

    # List active subagents while running
    listed = tool["list_tool"]["function"](active_only=True)
    assert listed["active_count"] == 1
    assert listed["subagents"][0]["job_id"] == jid

    # Release initial turn and collect result
    agents[0].release.set()
    done = tool["result_tool"]["function"](jid, wait=True)
    assert done["status"] == "completed"
    assert "steered=1" in done["result"]["output"]

    # Stateful follow-up on the SAME completed sub-agent instance
    resumed = tool["send_message_tool"]["function"](jid, "summarize findings", wait=True)
    assert resumed["success"] is True
    assert resumed["delivery"] == "resumed"
    assert "turns=2" in resumed["output"]


def test_queued_delivery_without_steering_and_cancel():
    started = threading.Event()
    release = threading.Event()
    seen_turns: list[str] = []

    class _PlainAgent:
        def __init__(self, name, tools=None, llm=None):
            self.name = name

        def chat(self, prompt):
            seen_turns.append(prompt)
            started.set()
            release.wait(timeout=3.0)
            return f"seen:{len(seen_turns)}:{prompt}"

    tool = create_subagent_tool(agent_factory=lambda **kw: _PlainAgent(**kw), default_background=True)
    bg = tool["function"](task="step 1", agent_name="plain")
    assert started.wait(timeout=3.0)

    # Send message while running on an agent without .steer() -> queued & drained
    q = tool["send_message_tool"]["function"](bg["job_id"], "extra hint while running")
    assert q["success"] is True
    assert q["delivery"] == "queued"

    release.set()
    done = tool["result_tool"]["function"](bg["job_id"], wait=True)
    assert done["status"] == "completed"
    assert seen_turns == ["step 1", "extra hint while running"]

    # Cancel test with InterruptController
    held: list[_StatefulSteeringAgent] = []

    def _f(name, tools=None, llm=None, message_steering=False):
        a = _StatefulSteeringAgent(name, tools, llm, message_steering=message_steering)
        held.append(a)
        return a

    t2 = create_subagent_tool(agent_factory=_f, default_background=True)
    bg2 = t2["function"](task="long job", agent_name="cancellable")
    deadline = time.monotonic() + 3.0
    while not held and time.monotonic() < deadline:
        time.sleep(0.01)
    assert held and held[0].started.wait(timeout=3.0)
    cancelled = t2["cancel_tool"]["function"](bg2["job_id"])
    assert cancelled["success"] is True
    assert cancelled["status"] == "cancelled"
    assert held[0].interrupted is True
