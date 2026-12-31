"""Regression tests for per-turn loop-guard/tool-results slot isolation across stream yield."""

import contextvars

from praisonaiagents import Agent
from praisonaiagents.agent.chat_mixin import _turn_results
from praisonaiagents.tools.injected import AgentState, Injected
from tests.unit.agent.test_handoff_to_waiting_agent import ModelServer


def test_paused_stream_keeps_turn_tool_results_across_interleaved_stream(tmp_path, monkeypatch):
    """Interleaving another stream in the same context must not overwrite a paused stream's tool results."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    seen_previous = []

    def step_one() -> str:
        """First tool in stream A."""
        return "result-from-step-one"

    def step_two(state: Injected[AgentState]) -> str:
        """Second tool in stream A that reads previous_tool_results."""
        seen_previous.append(list(state.previous_tool_results))
        return "result-from-step-two"

    def reply(request):
        system = str(request["messages"][0]["content"])
        tool_msgs = [m for m in request["messages"] if m["role"] == "tool"]
        if "agent-b" in system:
            return "b-chunk"
        # agent-a: round 1 runs step_one, round 2 runs step_two, round 3 answers.
        if len(tool_msgs) == 0:
            return [("step_one", {})]
        if len(tool_msgs) == 1:
            return [("step_two", {})]
        return "a-done"

    server = ModelServer(reply)
    try:
        monkeypatch.setenv("OPENAI_BASE_URL", server.url)
        monkeypatch.setenv("OPENAI_API_BASE", server.url)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-local")

        agent_a = Agent(
            name="agent-a",
            instructions="agent-a",
            llm="gpt-4o-mini",
            tools=[step_one, step_two],
            output="silent",
        )
        agent_b = Agent(
            name="agent-b",
            instructions="agent-b",
            llm="gpt-4o-mini",
            output="silent",
        )

        # Pause stream_a after it yields an initial chunk, then start stream_b in the same context.
        orig_turn = agent_a._start_stream_turn

        def paused_stream_turn(prompt, **kwargs):
            # Simulate stream_a having recorded a tool result before yielding a chunk,
            # pausing while stream_b runs, and resuming to execute step_two.
            res = _turn_results(agent_a)
            assert res is not None
            res.append("before-yield")
            yield "first-chunk"
            # After resumption in the same context (with stream_b paused),
            # _turn_results(agent_a) must STILL return stream_a's list!
            res_after = _turn_results(agent_a)
            assert res_after is res, f"lost per-turn slot across yield: {res_after!r}"
            res_after.append("after-yield")
            yield "second-chunk"
            return "completed"

        monkeypatch.setattr(agent_a, "_start_stream_turn", paused_stream_turn)

        s1 = agent_a.iter_stream("go-a")
        assert next(s1) == "first-chunk"

        # While s1 is paused, start s2 in the SAME context and pause it too.
        s2 = agent_b.iter_stream("go-b")
        assert next(s2) == "b-chunk"

        # Resume s1 while s2 is still open — s1 must still have its own slot.
        assert next(s1) == "second-chunk"
        assert list(s1) == []
        assert list(s2) == []

        # Also verify resuming a paused stream in a brand-new contextvars.Context works.
        s3 = agent_a.iter_stream("go-a-ctx")
        assert next(s3) == "first-chunk"
        fresh_ctx = contextvars.Context()
        assert fresh_ctx.run(next, s3) == "second-chunk"
        assert fresh_ctx.run(list, s3) == []

        # Also verify end-to-end tool execution sees previous_tool_results on agent_a.
        monkeypatch.setattr(agent_a, "_start_stream_turn", orig_turn)
        assert "".join(agent_a.iter_stream("run tools")) == "a-done"
        assert seen_previous == [["result-from-step-one"]]
    finally:
        server.close()
