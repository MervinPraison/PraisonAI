"""Offline Agent streaming against a real MCP stdio subprocess."""

import sys
from pathlib import Path

import pytest


def test_agent_stream_restarts_dead_mcp_runner_and_delivers_progress(monkeypatch, tmp_path):
    pytest.importorskip("mcp")
    from praisonaiagents import Agent, MCP
    from praisonaiagents.model_harness import ScriptedModel
    from praisonaiagents.streaming.events import StreamEventType
    from praisonaiagents.tools import trust

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(trust, "EXTERNAL_TOOL_NAMES", set(trust.EXTERNAL_TOOL_NAMES))
    server = Path(__file__).resolve().parents[2] / "fixtures" / "mcp_progress_server.py"
    model = ScriptedModel([
        ScriptedModel.tool_call("long_task", {"task": "index"}),
        "Index complete.",
    ])
    events = []
    release_file = tmp_path / "release-tool"

    def collect(event):
        events.append(event)
        if event.type == StreamEventType.TOOL_PROGRESS:
            # The server can return the tool result only after progress reaches the agent.
            release_file.touch()

    with MCP(command=sys.executable, args=[str(server), str(release_file)], timeout=15) as mcp:
        with Agent(
            instructions="Run the requested task.",
            llm=model,
            tools=mcp,
            output="silent",
            reflection=False,
            rules=False,
        ) as agent:
            agent.stream_emitter.add_callback(collect)
            original_runner = mcp.runner
            # Model a prior request detecting a closed transport.
            original_runner._dead = "MCP server connection lost"
            output = "".join(agent.start("Index the files.", stream=True))
            assert mcp.runner is not original_runner

    assert output == "Index complete."
    assert model.requests[0].stream
    assert "Completed index." in model.requests[-1].tool_results[0]["content"]
    progress = next(event for event in events if event.type == StreamEventType.TOOL_PROGRESS)
    result = next(event for event in events if event.type == StreamEventType.TOOL_CALL_RESULT)
    assert events.index(progress) < events.index(result)
    assert progress.tool_call["id"] == result.tool_call["id"]
    assert progress.content == "Started"
    assert progress.metadata["source"] == "mcp"
    assert progress.metadata["progress"] == 0.5
