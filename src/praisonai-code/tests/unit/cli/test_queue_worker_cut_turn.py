"""A queued run whose turn was cut by its time limit is not a finished run."""
import asyncio
import time

import pytest

from praisonaiagents import Agent, ExecutionConfig
from praisonaiagents.model_harness import ScriptedModel, ScriptedToolCall


def test_a_cut_turn_raises_in_the_worker():
    from praisonai_code.cli.features.queue.worker import WorkerPool

    def wait() -> str:
        """Wait a moment."""
        time.sleep(2)
        return "done"

    agent = Agent(instructions="x", tools=[wait], output="silent",
                  execution=ExecutionConfig(max_execution_time=1),
                  llm=ScriptedModel([ScriptedModel.tool_call("wait", {}), "done"]))
    agent.astream = None

    async def read():
        return [chunk async for chunk in WorkerPool._stream_agent(None, agent, "go")]

    with pytest.raises(InterruptedError):
        asyncio.run(read())
