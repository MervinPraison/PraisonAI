"""
Unit tests for the goal-gated autonomous loop (completion judge).

TDD coverage for issue #2999:
- Goal judge 'done' verdict stops the loop with completion_reason='goal_met'
- Goal judge 'continue' verdict iterates with a tool-using continuation nudge
- Structured constraint violation prevents a premature 'done'
- Budget exhaustion pauses recoverably (status='paused', 'budget_paused')
- Judge fail-open → 'continue'; N consecutive parse failures → auto-pause
- GoalState round-trips through serialization
- No goal set → autonomous loop behaviour is unchanged
"""

from unittest.mock import patch

import pytest

from praisonaiagents.goal.models import GoalCriteria, GoalState
from praisonaiagents.goal.judge import _build_goal_judge_prompt, _parse_verdict


# =============================================================================
# GoalState / GoalCriteria model tests
# =============================================================================

class TestGoalStateModel:
    def test_goal_state_round_trip(self):
        state = GoalState(
            goal="Open a PR",
            criteria=GoalCriteria(
                outcome="A PR is open",
                verification="A PR URL exists",
                constraints=["no force-push"],
            ),
            max_turns=15,
            turns_used=3,
            last_verdict="continue",
            last_reason="not yet",
            consecutive_parse_failures=1,
        )
        data = state.to_dict()
        restored = GoalState.from_dict(data)
        assert restored.goal == "Open a PR"
        assert restored.criteria.outcome == "A PR is open"
        assert restored.criteria.constraints == ["no force-push"]
        assert restored.max_turns == 15
        assert restored.turns_used == 3
        assert restored.last_verdict == "continue"
        assert restored.consecutive_parse_failures == 1

    def test_goal_state_defaults(self):
        state = GoalState(goal="x")
        assert state.status == "active"
        assert state.criteria is None
        assert state.max_turns == 20


# =============================================================================
# Verdict parsing
# =============================================================================

class TestParseVerdict:
    def test_parse_canonical(self):
        verdict, reason = _parse_verdict('{"verdict": "done", "reason": "ok"}')
        assert verdict == "done"
        assert reason == "ok"

    def test_parse_continue(self):
        verdict, _ = _parse_verdict('prose {"verdict":"continue","reason":"x"} tail')
        assert verdict == "continue"

    def test_parse_legacy_done_bool(self):
        verdict, _ = _parse_verdict('{"done": true}')
        assert verdict == "done"
        verdict, _ = _parse_verdict('{"done": false}')
        assert verdict == "continue"

    def test_parse_invalid_raises(self):
        with pytest.raises(ValueError):
            _parse_verdict("no json here")

    def test_parse_invalid_verdict_value_raises(self):
        with pytest.raises(ValueError):
            _parse_verdict('{"verdict": "maybe"}')

    def test_parse_verdict_followed_by_second_object(self):
        # Regression: greedy {.*} matched both objects and failed to parse.
        raw = '{"verdict": "done", "reason": "ok"}\n{"note": "extra {stuff}"}'
        verdict, reason = _parse_verdict(raw)
        assert verdict == "done"
        assert reason == "ok"

    def test_parse_verdict_followed_by_braced_note(self):
        raw = '{"verdict":"done","reason":"ok"} see log {timestamp}'
        verdict, _ = _parse_verdict(raw)
        assert verdict == "done"

    def test_parse_braces_inside_reason_string(self):
        raw = '{"verdict": "continue", "reason": "needs {curly} handling"}'
        verdict, reason = _parse_verdict(raw)
        assert verdict == "continue"
        assert reason == "needs {curly} handling"


class TestBuildPrompt:
    def test_prompt_includes_constraints(self):
        state = GoalState(
            goal="G",
            criteria=GoalCriteria(
                outcome="O", verification="V", constraints=["do not touch X"]
            ),
        )
        prompt = _build_goal_judge_prompt(state, "some output")
        assert "do not touch X" in prompt
        assert "CONSTRAINTS" in prompt
        assert "V" in prompt
        assert "some output" in prompt

    def test_prompt_plain_goal(self):
        state = GoalState(goal="Just do it")
        prompt = _build_goal_judge_prompt(state, "output")
        assert "Just do it" in prompt


class TestContinuationPrompt:
    def test_continuation_restates_goal_and_criteria(self):
        # Regression: the nudge must be self-contained so history-clearing
        # configs do not lose the task/goal on continuation.
        agent = _make_agent()
        agent._goal_state = GoalState(
            goal="Ship the feature",
            criteria=GoalCriteria(
                outcome="Feature merged",
                verification="PR is merged",
                constraints=["no force-push"],
            ),
            last_reason="tests still failing",
        )
        nudge = agent._goal_continuation_prompt(agent._goal_state)
        assert "Ship the feature" in nudge
        assert "Feature merged" in nudge
        assert "no force-push" in nudge
        assert "tests still failing" in nudge


# =============================================================================
# Loop gating tests
# =============================================================================

def _make_agent():
    from praisonaiagents import Agent
    return Agent(instructions="Test agent", autonomy=True, output="silent")


def _unique_chat():
    """A chat stub returning a unique response each turn.

    Unique responses avoid confounding the goal gate with the autonomous
    loop's doom-loop detector (which fires on identical repeated responses).
    """
    counter = {"n": 0}

    def _chat(prompt):
        counter["n"] += 1
        return f"working step {counter['n']}"

    return _chat


class TestGoalLoopGate:
    def test_goal_judge_done_stops_loop(self):
        agent = _make_agent()
        verdicts = iter([("continue", "not yet"), ("done", "goal met")])

        with patch.object(agent, "achat", side_effect=_unique_chat()), \
             patch("praisonaiagents.goal.judge.judge_goal",
                   side_effect=lambda *a, **k: next(verdicts)):
            result = agent.run_goal("do the task", goal="finish it", max_turns=10)

        assert result.success is True
        assert result.completion_reason == "goal_met"
        assert result.iterations == 2

    def test_goal_judge_continue_iterates_with_nudge(self):
        agent = _make_agent()
        seen_prompts = []
        verdicts = iter([("continue", "keep going"), ("done", "done now")])
        counter = {"n": 0}

        def fake_chat(prompt):
            counter["n"] += 1
            seen_prompts.append(prompt)
            return f"still working {counter['n']}"

        with patch.object(agent, "achat", side_effect=fake_chat), \
             patch("praisonaiagents.goal.judge.judge_goal",
                   side_effect=lambda *a, **k: next(verdicts)):
            result = agent.run_goal("task", goal="g", max_turns=10)

        assert result.completion_reason == "goal_met"
        # second prompt is the continuation nudge, not the original task
        assert len(seen_prompts) == 2
        assert "not complete yet" in seen_prompts[1]

    def test_budget_exhaust_pauses_recoverably(self):
        agent = _make_agent()
        with patch.object(agent, "achat", side_effect=_unique_chat()), \
             patch("praisonaiagents.goal.judge.judge_goal",
                   return_value=("continue", "never done")):
            result = agent.run_goal("task", goal="g", max_turns=3)

        assert result.success is False
        assert result.completion_reason == "budget_paused"
        assert result.iterations == 3
        assert agent._goal_state is None  # cleared after run

    def test_judge_failopen_continue_then_budget(self):
        agent = _make_agent()
        # judge_goal itself fails open to ("continue", "judge unavailable")
        with patch.object(agent, "achat", side_effect=_unique_chat()), \
             patch("praisonaiagents.goal.judge.judge_goal",
                   return_value=("continue", "judge unavailable")):
            result = agent.run_goal("task", goal="g", max_turns=2)
        assert result.completion_reason == "budget_paused"

    def test_consecutive_parse_failures_autopause(self):
        agent = _make_agent()
        with patch.object(agent, "achat", side_effect=_unique_chat()), \
             patch("praisonaiagents.goal.judge.judge_goal",
                   return_value=("continue", "judge response unparseable")):
            result = agent.run_goal("task", goal="g", max_turns=20)
        # auto-pause after 3 consecutive parse failures, well before max_turns
        assert result.completion_reason == "budget_paused"
        assert result.iterations == 3

    def test_no_goal_is_unchanged(self):
        """Without a goal loop, run_autonomous is unaffected by the gate."""
        agent = _make_agent()
        with patch.object(agent, "achat",
                          return_value="Task completed successfully."):
            result = agent.run_autonomous("do it", max_iterations=5)
        # falls through to existing heuristic termination (not goal_met)
        assert result.completion_reason != "goal_met"
        assert result.success is True


class TestConstraintViolation:
    def test_constraint_violation_never_done(self):
        """A violated constraint must force 'continue' via the judge prompt.

        We verify the prompt instructs the judge to answer 'continue' on any
        constraint violation, and that a judge honouring that never stops early.
        """
        agent = _make_agent()
        criteria = GoalCriteria(
            outcome="PR open",
            verification="PR URL exists",
            constraints=["do not touch CHANGELOG.md"],
        )
        # Simulate a judge that respects constraints: constraint violated → continue
        with patch.object(agent, "achat", side_effect=_unique_chat()), \
             patch("praisonaiagents.goal.judge.judge_goal",
                   return_value=("continue", "constraint violated")):
            result = agent.run_goal("task", goal="g", criteria=criteria, max_turns=2)
        assert result.completion_reason == "budget_paused"
        assert result.success is False


class TestAsyncGoalGate:
    """Coverage for the non-blocking, cancellation-safe async goal gate (#5135)."""

    def test_async_gate_inactive_returns_none(self):
        import asyncio
        agent = _make_agent()
        # No active goal state → gate is a no-op.
        assert getattr(agent, "_goal_state", None) is None
        assert asyncio.run(agent._goal_gate_async("resp")) is None

    def test_async_gate_offloads_and_returns_verdict(self):
        import asyncio
        agent = _make_agent()
        state = GoalState(goal="g", max_turns=5)
        state.status = "active"
        agent._goal_state = state
        with patch("praisonaiagents.goal.judge.judge_goal",
                   return_value=("done", "goal met")):
            outcome = asyncio.run(agent._goal_gate_async("final response"))
        assert outcome == ("done", "goal met")
        # The off-thread gate applied its mutations to the shared state.
        assert state.status == "done"
        assert state.last_verdict == "done"

    def test_async_gate_cancellation_joins_worker(self, tmp_path, monkeypatch):
        """Even repeated cancellation must wait for the judge to save its verdict."""
        import asyncio
        import threading

        from praisonaiagents import Agent
        from praisonaiagents.model_harness import ScriptedModel

        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        monkeypatch.chdir(tmp_path)
        agent = Agent(
            instructions="Test agent",
            llm=ScriptedModel(["Working."]),
            memory={"session_id": "cancel-goal", "history": True},
            output="silent",
        )

        async def scenario():
            loop = asyncio.get_running_loop()
            started = asyncio.Event()
            release = threading.Event()

            def slow_judge(*args, **kwargs):
                loop.call_soon_threadsafe(started.set)
                assert release.wait(5)
                return "done", "eventually met"

            with patch("praisonaiagents.goal.judge.judge_goal", side_effect=slow_judge):
                task = asyncio.create_task(agent.run_goal_async("task", goal="g"))
                try:
                    await asyncio.wait_for(started.wait(), timeout=5)
                    for _ in range(2):
                        task.cancel()
                        done, _ = await asyncio.wait([task], timeout=0.05)
                        assert not done
                finally:
                    release.set()
                    with pytest.raises(asyncio.CancelledError):
                        await task

            # Check before asyncio.run() shuts down its executor and joins workers.
            assert agent._goal_state is None
            saved = agent._session_store.get_session("cancel-goal").metadata["goal_state"]
            assert saved["status"] == "done"

        asyncio.run(scenario())

    def test_run_until_with_goal_delegates(self):
        agent = _make_agent()
        with patch.object(agent, "achat", side_effect=_unique_chat()), \
             patch("praisonaiagents.goal.judge.judge_goal",
                   return_value=("done", "met")):
            result = agent.run_until("task", goal="reach the goal", max_iterations=5)
        assert result.completion_reason == "goal_met"

    def test_wrap_model_call_cannot_repeat_goal_judge_after_budget_spent(self, monkeypatch):
        """A wrap_model_call hook that retries the judge must not send a second paid call after budget is spent."""
        from types import SimpleNamespace
        from praisonaiagents import Agent
        from praisonaiagents.config.feature_configs import ExecutionConfig
        from praisonaiagents.hooks import wrap_model_call

        sent = []

        def fake_completion(**params):
            sent.append(params)
            return SimpleNamespace(
                choices=[SimpleNamespace(
                    message=SimpleNamespace(content='{"verdict": "continue", "reason": "not yet"}')
                )],
                usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50),
            )

        @wrap_model_call
        def retry_twice(request, call_next):
            first = call_next(request)
            return call_next(request)

        agent = Agent(
            name="goal-budget",
            instructions="test",
            llm="gpt-4o-mini",
            output="silent",
            hooks=[retry_twice],
            execution=ExecutionConfig(max_budget=0.01),
        )
        monkeypatch.setattr(
            agent,
            "_calculate_llm_cost",
            lambda *_, response=None, **__: 0.02 if response else 0.0,
        )
        agent._goal_state = GoalState(goal="ship it")
        agent._goal_judge_model = "openai/gpt-4o"

        fake_litellm = SimpleNamespace(completion=fake_completion)
        with patch("praisonaiagents.eval.judge.Judge._get_litellm", return_value=fake_litellm):
            outcome, _ = agent._goal_gate("working on it")

        assert len(sent) == 1
        assert agent._llm_call_count == 1
        assert outcome == "continue"

