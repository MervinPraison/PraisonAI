"""Regression tests for #7878.

- A TypeError inside a Task callback runs the callback once and keeps its message.
- Task.non_fatal_errors is per-run state (batch items and repeated start()).
- Broken or ambiguous loop stop signals fail closed (repeat until(), judge "done").
"""
import asyncio

import pytest

from praisonaiagents import AgentFlow, AgentTeam, Task
from praisonaiagents.goal.judge import _parse_verdict
from praisonaiagents.workflows import StepResult, WorkflowContext, repeat


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _task(callback, description="d"):
    return Task(
        name="t",
        description=description,
        expected_output="x",
        handler=lambda ctx: "item-" + str(ctx.variables.get("x", "hello")),
        on_task_complete=callback,
    )


class TestCallbackRunsOnce:
    def test_single_param_type_error_not_retried(self):
        sent = []

        def publish(output):
            sent.append(output.raw)
            return "%d chars" % output.raw

        t = _task(publish)
        AgentTeam(agents=[], tasks=[t], output="silent").start()
        assert len(sent) == 1
        assert len(t.non_fatal_errors) == 1
        assert "real number is required" in t.non_fatal_errors[0]

    def test_two_param_type_error_keeps_real_message(self):
        seen = []

        def notify(output, metadata):
            seen.append(metadata["task_name"])
            return int(None)

        t = _task(notify)
        AgentTeam(agents=[], tasks=[t], output="silent").start()
        assert seen == ["t"]
        assert len(t.non_fatal_errors) == 1
        assert "metadata" not in t.non_fatal_errors[0]
        assert "NoneType" in t.non_fatal_errors[0]

    def test_async_type_error_not_retried(self):
        calls = []

        async def publish(output):
            calls.append(output.raw)
            raise TypeError("inner bug")

        t = _task(publish)
        asyncio.run(AgentTeam(agents=[], tasks=[t], output="silent").astart())
        assert len(calls) == 1
        assert t.non_fatal_errors == ["callback: inner bug"]

    def test_single_positional_callback_with_keyword_options_runs(self):
        calls = []

        def publish(output, *, enabled=True):
            if enabled:
                calls.append(output.raw)

        task = _task(publish)
        AgentTeam(agents=[], tasks=[task], output="silent").start()

        assert calls == ["item-hello"]
        assert task.non_fatal_errors == []

    def test_async_callable_object_is_awaited(self):
        calls = []

        class Hook:
            async def __call__(self, output):
                calls.append(output.raw)

        t = _task(Hook())
        AgentTeam(agents=[], tasks=[t], output="silent").start()
        assert calls == ["item-hello"]
        assert t.non_fatal_errors == []


class TestNonFatalErrorsPerRun:
    def test_batch_and_repeat_start_do_not_leak(self):
        def flaky(output):
            if "boom" in output.raw:
                raise RuntimeError("webhook down for " + output.raw)

        t = _task(flaky, description="process {{x}}")
        team = AgentTeam(agents=[], tasks=[t], output="silent")
        batch = team.start_for_each([{"x": "boom"}, {"x": "ok1"}])
        assert len(batch["items"]) == 2

        team.variables = {"x": "ok3"}
        team.start()
        assert t.result.raw == "item-ok3"
        assert t.result.non_fatal_errors is None
        assert t.non_fatal_errors == []

    def test_consecutive_starts_clear_previous_error(self):
        def notify(output):
            if output.raw == "item-first":
                raise RuntimeError("first notification failed")

        task = _task(notify, description="process {{x}}")
        team = AgentTeam(agents=[], tasks=[task], output="silent")
        team.variables = {"x": "first"}
        team.start()
        assert task.result.non_fatal_errors == ["callback: first notification failed"]

        team.variables = {"x": "second"}
        team.start()
        assert task.result.raw == "item-second"
        assert task.result.non_fatal_errors is None
        assert task.non_fatal_errors == []

    def test_reset_helpers_clear_and_restore(self):
        t = _task(None)
        team = AgentTeam(agents=[], tasks=[t], output="silent")
        t.non_fatal_errors.append("old")
        snapshot = team._snapshot_task_state()
        team._reset_task_state_for_item()
        assert t.non_fatal_errors == []
        team._restore_task_state(snapshot)
        assert t.non_fatal_errors == ["old"]


class TestStopSignals:
    def test_repeat_until_exception_fails_instead_of_running_all(self):
        calls = {"n": 0}

        def generator(ctx: WorkflowContext):
            calls["n"] += 1
            return StepResult(output="DONE" if calls["n"] >= 2 else "")

        flow = AgentFlow(steps=[repeat(
            generator,
            until=lambda ctx: ctx.previous_reslt == "DONE",
            max_iterations=10,
        )])
        try:
            res = flow.start("go")
        except ValueError as exc:
            assert "until()" in str(exc)
        else:
            assert res.get("status") != "completed"
        assert calls["n"] == 1

    @pytest.mark.parametrize("raw", ['{"done": "false"}', '{"done": "no", "reason": "tests fail"}', '{"done": 0}'])
    def test_judge_string_false_is_continue(self, raw):
        assert _parse_verdict(raw)[0] == "continue"

    @pytest.mark.parametrize("raw", ['{"done": true}', '{"done": "true"}', '{"done": "Yes"}'])
    def test_judge_unambiguous_yes_is_done(self, raw):
        assert _parse_verdict(raw)[0] == "done"

    def test_judge_ambiguous_done_is_unparseable(self):
        with pytest.raises(ValueError):
            _parse_verdict('{"done": "maybe"}')
