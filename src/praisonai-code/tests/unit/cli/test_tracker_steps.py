"""``praisonai tracker`` records every tool call and every chat as one step."""
from types import SimpleNamespace

import pytest

from praisonai_code.cli.commands import tracker


class FakeAgent:
    def __init__(self, **kwargs):
        pass

    def execute_tool(self, name, *args, **kwargs):
        if name == "bad":
            raise ValueError("no such file")
        return f"{name} ok\nsecond line"

    def chat(self, prompt, **kwargs):
        if prompt == "fail":
            raise RuntimeError("model is down")
        self.execute_tool("read_file", "a.txt", limit=3)
        with pytest.raises(ValueError):
            self.execute_tool("bad")
        return "answer " * 20

    def run_autonomous(self, prompt, max_iterations):
        self.chat(prompt)
        return SimpleNamespace(iterations=1, actions=[], completion_reason="goal", success=True)


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setattr("praisonaiagents.Agent", FakeAgent)
    seen = []

    def call(task):
        result = tracker._run_tracked_task(task, [], 5, None, False, seen.append)
        assert seen == result.steps
        assert all(step.duration_seconds >= 0 and step.timestamp for step in seen)
        return result, [(s.step_number, s.action_type, s.action_name, s.input_summary,
                         s.output_summary, s.success, s.error) for s in seen]

    return call


def test_steps_of_a_good_turn(run):
    result, steps = run("go")
    assert steps == [
        (2, "tool_call", "read_file", "('a.txt',){'limit': 3}", "read_file ok second line", True, None),
        (3, "tool_error", "bad", "(){}", "", False, "no such file"),
        (3, "chat", "thinking", "go", tracker._summarize_text("answer " * 20), True, None),
    ]
    assert sorted(result.tools_used) == ["bad", "read_file"]


def test_step_of_a_failed_chat(run):
    result, steps = run("fail")
    assert steps == [(1, "error", "chat_error", "fail", "", False, "model is down")]
    assert result.completion_reason == "error"


@pytest.mark.parametrize("command", ["run", "judge"])
@pytest.mark.parametrize("options,expected", [
    ([], tracker.AUTONOMY_DEFAULT_TOOLS),
    (["--extended"], tracker.AUTONOMY_DEFAULT_TOOLS + tracker.EXTENDED_TOOLS),
    (["--extended", "--tools", "a, b"], ["a", "b"]),
])
def test_tool_names_and_live_steps(monkeypatch, command, options, expected):
    from typer.testing import CliRunner

    seen = {}
    monkeypatch.setattr(tracker, "_get_tools", lambda names: seen.update(names=names) or [])

    def task(**kwargs):
        kwargs["step_callback"](tracker.TrackedStep(1, "", "chat", "thinking", "", "", 0.5, True))
        return tracker.TrackerResult("t", True, "goal", 1, 0.5)

    monkeypatch.setattr(tracker, "_run_tracked_task", task)
    monkeypatch.setattr("praisonaiagents.eval.Judge", lambda **k: SimpleNamespace(
        run=lambda **k: SimpleNamespace(score=9, reasoning="", suggestions=[])))
    result = CliRunner().invoke(tracker.app, [command, "t", *options])
    assert result.exit_code == 0, result.output
    assert seen["names"] == expected
    assert "✅ chat: thinking (0.50s)" in result.output


def test_input_of_a_step_is_read_after_the_call(run, monkeypatch):
    """``Agent.execute_tool`` may change the arguments in place; the step shows what ran."""
    def execute_tool(self, name, arguments):
        arguments["path"] = "b.txt"
        return "ok"

    monkeypatch.setattr(FakeAgent, "execute_tool", execute_tool)
    monkeypatch.setattr(FakeAgent, "chat", lambda self, prompt: self.execute_tool("read_file", {"path": "a.txt"}))
    _, steps = run("go")
    assert steps[0][3] == "({'path': 'b.txt'},){}"


@pytest.mark.parametrize("failing_type", ["tool_call", "chat"])
def test_a_raising_callback_does_not_add_a_failed_step(monkeypatch, failing_type):
    """Only a failed call is a failed step, not a callback that raised after a good one."""
    monkeypatch.setattr("praisonaiagents.Agent", FakeAgent)
    seen = []

    def callback(step):
        seen.append(step)
        if step.action_type == failing_type:
            raise RuntimeError("cannot print")

    if failing_type == "tool_call":
        monkeypatch.setattr(FakeAgent, "chat", lambda self, prompt: self.execute_tool("read_file"))
    else:
        monkeypatch.setattr(FakeAgent, "chat", lambda self, prompt: "answer")

    result = tracker._run_tracked_task("go", [], 5, None, False, callback)

    assert result.completion_reason == "error"
    assert seen == result.steps
    recorded = [(s.action_type, s.success) for s in seen]
    if failing_type == "tool_call":
        # The chat that made the call did fail.
        assert recorded == [("tool_call", True), ("error", False)]
    else:
        assert recorded == [("chat", True)]
