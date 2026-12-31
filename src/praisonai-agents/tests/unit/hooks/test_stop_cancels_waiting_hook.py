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
