"""`praisonai workflow run` runs the steps of a file, or fails. It never reports success for nothing."""

import sys

import pytest

NESTED = """
workflow:
  name: Blog
  agents:
    writer: {role: Writer, goal: Write, instructions: Write}
  steps:
    - agent: writer
      action: Write
"""


@pytest.fixture
def workflow(tmp_path, monkeypatch, capsys):
    """Run `praisonai workflow <verb> flow.yaml ...` and return the exit code and the output."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("PRAISONAI_ALLOW_JOB_WORKFLOWS", "true")

    def run(text, *options, verb="run"):
        from praisonai.__main__ import main

        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        (tmp_path / "flow.yaml").write_text(text)
        monkeypatch.setattr(sys, "argv", ["praisonai", "workflow", verb, "flow.yaml", *options])
        with pytest.raises(SystemExit) as stop:
            main()
        return stop.value.code, " ".join(capsys.readouterr().out.split())

    return run


@pytest.mark.parametrize("kind", ["job", "hybrid"])
def test_a_job_file_runs_its_steps(workflow, tmp_path, kind):
    text = f"type: {kind}\nname: build\nsteps:\n  - name: make\n    run: mkdir made\n"
    code, out = workflow(text, "--dry-run")
    assert code == 0 and "1 steps planned" in out and not (tmp_path / "made").exists()
    assert workflow(text)[0] == 0
    assert (tmp_path / "made").is_dir()
    assert workflow(text)[0] == 1  # the folder exists now, so mkdir fails


def test_a_job_file_still_needs_the_permission(workflow, tmp_path, monkeypatch):
    monkeypatch.delenv("PRAISONAI_ALLOW_JOB_WORKFLOWS")
    code, out = workflow("type: job\nsteps:\n  - run: mkdir made\n")
    assert code == 1 and "PRAISONAI_ALLOW_JOB_WORKFLOWS=true" in out
    assert not (tmp_path / "made").exists()


@pytest.mark.parametrize("verb", ["run", "validate"])
@pytest.mark.parametrize("text, hint", [
    pytest.param(NESTED, "Move `steps:` and `agents:` out of `workflow:`", id="workflow-as-root"),
    pytest.param("agents:\n  writer: {role: Writer, goal: g, instructions: i}\n", "praisonai flow.yaml", id="only-agents"),
    pytest.param("type: job\nname: x\nsteps: []\n", "Add `steps:` to the file.", id="empty-job"),
])
def test_a_file_without_steps_is_an_error(workflow, verb, text, hint):
    code, out = workflow(text, verb=verb)
    assert code == 1 and "no steps to run" in out and hint in out
    assert "success" not in out and "is valid" not in out


def test_a_broken_job_file_is_an_error(workflow):
    code, out = workflow("type: job\nflags: 5\nsteps:\n  - run: mkdir made\n")
    assert code == 1 and "Workflow failed" in out and "completed" not in out


@pytest.mark.parametrize("kind, steps, valid", [
    ("job", "  - run: mkdir made", True),
    ("job", "  - agent: {instructions: Help}", True),
    ("hybrid", "  - parallel:\n      - run: mkdir made", True),
    ("hybrid", "  - parallel:\n      - typo: mkdir made", False),
    ("job", "  - typo: mkdir made", False),
    ("job", "  - not-a-mapping", False),
    ("job", "  - run: mkdir made\n    if: true", False),
    ("hybrid", "  - run: mkdir made\n    if: false", False),
    ("job", "  - run: mkdir made\n    if: 'True'", True),
    ("job", "  - run: mkdir made\n    if: 'True +'", False),
    ("hybrid", "  - run: mkdir made\n    if: 'len(flags)'", False),
    ("hybrid", "  - run: mkdir made\n    if: '{{ flags.major and 1 < 2 }}'", True),
    ("job", "  - agent: null", False),
    ("hybrid", "  - parallel:\n      - agent: null", False),
    ("job", "  - run: [echo, hello]", False),
    ("hybrid", "  - workflow: null", False),
    ("job", "  - run: '  '", False),
    ("hybrid", "  - parallel:\n      - run: ''", False),
    ("hybrid", "  - workflow: {}", False),
    ("hybrid", "  - workflow: ' '", False),
    ("hybrid", "  - parallel:\n      - workflow: missing", False),
])
def test_job_validation_matches_both_entrypoints(tmp_path, monkeypatch, workflow, kind, steps, valid):
    from praisonai.cli.features.workflow import WorkflowHandler

    monkeypatch.delenv("PRAISONAI_ALLOW_JOB_WORKFLOWS")
    code, out = workflow(f"type: {kind}\nname: build\nsteps:\n{steps}\n", verb="validate")
    assert (code == 0) is valid, out
    assert WorkflowHandler().action_validate([str(tmp_path / "flow.yaml")]) is valid
    assert not (tmp_path / "made").exists()


def test_exported_validator_rejects_empty_workflow(tmp_path):
    from praisonai.cli.features.workflow import WorkflowHandler

    path = tmp_path / "empty.yaml"
    path.write_text("name: empty\nsteps: []\n")
    assert WorkflowHandler().action_validate([str(path)]) is False


@pytest.mark.parametrize("parallel", [False, True])
def test_hybrid_workflow_accepts_agent_shorthand(workflow, tmp_path, monkeypatch, parallel):
    from unittest.mock import Mock
    from praisonai.cli.features.workflow import WorkflowHandler

    agent = Mock()
    agent.chat.return_value = "summary"
    monkeypatch.setattr("praisonaiagents.Agent", Mock(return_value=agent))
    step = "  - parallel:\n      - workflow: researcher" if parallel else "  - workflow: researcher"
    text = (
        "type: hybrid\nagents:\n"
        "  researcher: {instructions: Help, goal: Summarize}\n"
        f"steps:\n{step}\n"
    )
    code, out = workflow(text, verb="validate")
    handler = WorkflowHandler()
    assert (code == 0, handler.action_validate([str(tmp_path / "flow.yaml")])) == (True, True), out
    dry_code, dry_out = workflow(text, "--dry-run")
    assert dry_code == 0 and "1 steps planned" in dry_out
    agent.chat.assert_not_called()
    run_code, run_out = workflow(text)
    assert run_code == 0, run_out
    agent.chat.assert_called_once_with("Summarize")


def test_hybrid_parallel_children_respect_conditions(workflow, monkeypatch):
    from praisonai.cli.features.hybrid_workflow import HybridWorkflowExecutor

    checked = []

    def fake_run(self, kind, step, flags):
        checked.append(step["run"])
        return {"ok": True, "output": "done"}

    monkeypatch.setattr(HybridWorkflowExecutor, "_execute_job_step", fake_run)
    text = (
        "type: hybrid\nsteps:\n"
        "  - parallel:\n"
        "      - {run: skip this, if: 'False'}\n"
        "      - {run: keep this, if: 'True'}\n"
    )
    code, out = workflow(text)
    assert code == 0, out
    assert checked == ["keep this"]


@pytest.mark.parametrize("kind", ["job", "hybrid"])
@pytest.mark.parametrize(("condition", "message"), [
    ("false", "if condition must be a string"),
    ("true", "if condition must be a string"),
    ("'True +'", "invalid if condition syntax"),
    ("'len(flags)'", "unsupported if condition expression"),
])
def test_run_checks_the_whole_definition_before_dispatch(workflow, monkeypatch, kind, condition, message):
    from praisonai.cli.features.hybrid_workflow import HybridWorkflowExecutor
    from praisonai.cli.features.job_workflow import JobWorkflowExecutor

    called = []

    def executed(*args):
        called.append(args)
        return {"ok": True, "output": "done"}

    monkeypatch.setattr(JobWorkflowExecutor, "_execute_step", executed)
    monkeypatch.setattr(HybridWorkflowExecutor, "_execute_job_step", executed)
    if kind == "hybrid":
        invalid_step = f"  - parallel:\n      - {{run: second, if: {condition}}}\n"
    else:
        invalid_step = f"  - {{run: second, if: {condition}}}\n"
    code, out = workflow(f"type: {kind}\nsteps:\n  - run: first\n" + invalid_step)
    assert not called
    assert code == 1 and message in out


@pytest.mark.parametrize("options", [(), ("--dry-run",)])
def test_job_rejects_blank_later_command_before_dispatch(workflow, monkeypatch, options):
    from praisonai.cli.features.job_workflow import JobWorkflowExecutor

    called = []
    monkeypatch.setattr(JobWorkflowExecutor, "_execute_step", lambda *args: called.append(args))
    code, out = workflow("type: job\nsteps:\n  - run: first\n  - run: '  '\n", *options)
    assert code == 1 and "Step 2 run command must not be blank" in out
    assert not called


def test_hybrid_parallel_reports_condition_evaluation_error(workflow, monkeypatch):
    from praisonai.cli.features.hybrid_workflow import HybridWorkflowExecutor

    called = []
    monkeypatch.setattr(HybridWorkflowExecutor, "_execute_job_step", lambda *args: called.append(args))
    text = (
        "type: hybrid\nsteps:\n"
        "  - parallel:\n"
        "      - {run: echo first, if: '1 / 0'}\n"
    )
    code, out = workflow(text)
    assert code == 1, out
    assert not called


@pytest.mark.parametrize("kind", ["job", "hybrid"])
def test_top_level_condition_error_is_not_a_skip(workflow, monkeypatch, kind):
    from praisonai.cli.features.job_workflow import JobWorkflowExecutor

    called = []
    monkeypatch.setattr(JobWorkflowExecutor, "_execute_step", lambda *args: called.append(args))
    text = (
        f"type: {kind}\nsteps:\n"
        "  - {run: skip, if: 'False'}\n"
        "  - {run: invalid, if: '1 / 0'}\n"
    )
    code, out = workflow(text)
    assert code == 1 and "if condition could not be evaluated" in out
    assert "skipped (condition false)" in out
    assert not called


@pytest.mark.parametrize("kind", ["job", "hybrid"])
def test_env_condition_requires_membership_syntax(workflow, monkeypatch, kind):
    monkeypatch.setenv("PRAISONAI_REVIEW_MARKER", "set")
    invalid = f"type: {kind}\nsteps:\n  - run: check\n    if: env.PRAISONAI_REVIEW_MARKER\n"
    code, out = workflow(invalid, verb="validate")
    assert code == 1 and "use membership to check if an environment variable is set" in out

    valid = invalid.replace("env.PRAISONAI_REVIEW_MARKER", "\"'PRAISONAI_REVIEW_MARKER' in env\"")
    code, out = workflow(valid, "--dry-run")
    assert code == 0 and "1 steps planned" in out


@pytest.mark.parametrize("kind", ["job", "hybrid"])
@pytest.mark.parametrize("first_failure", ["condition", "execution"])
def test_continue_on_error_keeps_running_later_successes(workflow, monkeypatch, kind, first_failure):
    from praisonai.cli.features.job_workflow import JobWorkflowExecutor

    dispatched = []

    def execute(self, step_type, target, step, flags):
        dispatched.append(target)
        return {"ok": target != "first"}

    monkeypatch.setattr(JobWorkflowExecutor, "_execute_step", execute)
    condition = ", if: '1 / 0'" if first_failure == "condition" else ""
    text = (
        f"type: {kind}\nsteps:\n"
        f"  - {{run: first, continue_on_error: true{condition}}}\n"
        "  - run: second\n"
        "  - run: third\n"
    )
    code, out = workflow(text)
    assert code == 1 and "workflow failed" in out.lower()
    expected = ["second", "third"] if first_failure == "condition" else ["first", "second", "third"]
    assert dispatched == expected


@pytest.mark.parametrize("kind", ["job", "hybrid"])
def test_a_preview_needs_no_permission(workflow, tmp_path, monkeypatch, kind):
    monkeypatch.delenv("PRAISONAI_ALLOW_JOB_WORKFLOWS")
    code, out = workflow(f"type: {kind}\nsteps:\n  - run: mkdir made\n", "--dry-run")
    assert code == 0 and "1 steps planned" in out
    assert not (tmp_path / "made").exists()


@pytest.mark.parametrize("command, status", [("echo ok", "completed"), ("mkdir no/such/parent", "failed")])
def test_a_saved_job_run_has_its_outcome(workflow, monkeypatch, command, status):
    import contextlib
    from types import SimpleNamespace

    seen = []

    @contextlib.contextmanager
    def record(run_id, **_):
        run = SimpleNamespace(status="completed")
        yield run
        seen.append(run.status)

    monkeypatch.setattr("praisonai.replay.recorder.record", record)
    workflow(f"type: job\nsteps:\n  - run: {command}\n", "--save")
    assert seen == [status]
